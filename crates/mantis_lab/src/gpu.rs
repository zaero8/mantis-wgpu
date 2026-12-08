//! Native Vulkan buffer transport with a scripted Rust controller.

use crate::controller::{
    encode_sensor_for, scripted_intent, IntentPacket, ProtocolError, SensorFrame, SensorResolution,
    INTENT_BYTES, SENSOR_HEADER_BYTES,
};
use std::{error::Error, fmt, sync::mpsc, time::Duration};

// Verify the input header and one aligned word of luminance on the device.
const INPUT_PROBE_BYTES: usize = SENSOR_HEADER_BYTES + 4;
const PROBE_END: usize = INTENT_BYTES + INPUT_PROBE_BYTES;
const READBACK_BYTES: usize = (PROBE_END + 7) & !7;

#[derive(Debug)]
pub enum GpuError {
    Adapter(String),
    Device(String),
    Poll(String),
    Map(String),
    MissingCallback,
    InputMismatch,
    Protocol(ProtocolError),
}

impl fmt::Display for GpuError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Adapter(error) => write!(f, "request a headless Vulkan adapter: {error}"),
            Self::Device(error) => write!(f, "request a wgpu device: {error}"),
            Self::Poll(error) => write!(f, "wait for controller buffer transfer: {error}"),
            Self::Map(error) => write!(f, "map controller readback buffer: {error}"),
            Self::MissingCallback => f.write_str("GPU readback completed without a mapping callback"),
            Self::InputMismatch => f.write_str("GPU sensor header or pixel sample differs from upload"),
            Self::Protocol(error) => fmt::Display::fmt(error, f),
        }
    }
}

impl Error for GpuError {}

impl From<ProtocolError> for GpuError {
    fn from(error: ProtocolError) -> Self {
        Self::Protocol(error)
    }
}

pub struct GpuStub {
    _instance: wgpu::Instance,
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    sensor_slots: [wgpu::Buffer; 2],
    next_slot: usize,
    intention: wgpu::Buffer,
    readback: wgpu::Buffer,
    input: Vec<u8>,
    resolution: SensorResolution,
}

impl GpuStub {
    pub fn connect() -> Result<Self, GpuError> {
        Self::connect_for(SensorResolution::Baseline)
    }

    pub fn connect_for(resolution: SensorResolution) -> Result<Self, GpuError> {
        let (instance, info, device, queue) = connect_device(4)?;

        let make_buffer = |label, size: usize, usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: size as u64,
                usage,
                mapped_at_creation: false,
            })
        };
        let exchange = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let sensor_slots = [
            make_buffer("Mantis sensor A", resolution.packet_bytes(), exchange),
            make_buffer("Mantis sensor B", resolution.packet_bytes(), exchange),
        ];
        let intention = make_buffer("Mantis intention", INTENT_BYTES, exchange);
        let readback = make_buffer(
            "Mantis controller readback",
            READBACK_BYTES,
            wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        );
        Ok(Self {
            _instance: instance, info, device, queue, sensor_slots, next_slot: 0,
            intention, readback, input: vec![0; resolution.packet_bytes()], resolution,
        })
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    pub fn exchange(&mut self, sensor: SensorFrame<'_>) -> Result<IntentPacket, GpuError> {
        let tick = sensor.state_tick;
        encode_sensor_for(self.resolution, sensor, &mut self.input)?;
        let script = scripted_intent(tick).encode();
        let current = &self.sensor_slots[self.next_slot];
        self.queue.write_buffer(current, 0, &self.input);
        self.queue.write_buffer(&self.intention, 0, &script);

        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Mantis controller transfer"),
        });
        encoder.copy_buffer_to_buffer(&self.intention, 0, &self.readback, 0, INTENT_BYTES as u64);
        encoder.copy_buffer_to_buffer(
            current, 0, &self.readback, INTENT_BYTES as u64, INPUT_PROBE_BYTES as u64,
        );
        let submission = self.queue.submit([encoder.finish()]);

        let bytes = read_device_result::<READBACK_BYTES>(&self.device, &self.readback, submission)?;
        let outcome = if bytes[INTENT_BYTES..PROBE_END] == self.input[..INPUT_PROBE_BYTES] {
            IntentPacket::decode(&bytes[..INTENT_BYTES], tick).map_err(GpuError::from)
        } else {
            Err(GpuError::InputMismatch)
        };
        if outcome.is_ok() {
            self.next_slot ^= 1;
        }
        outcome
    }
}

pub(crate) fn connect_device(
    storage_buffers: u32,
) -> Result<(wgpu::Instance, wgpu::AdapterInfo, wgpu::Device, wgpu::Queue), GpuError> {
    // This crate enables the Vulkan backend and uses no display surface.
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..Default::default()
    });
    let adapter = match std::env::var("WGPU_ADAPTER_NAME") {
        Ok(name) => {
            let filter = name.trim().to_lowercase();
            if filter.is_empty() {
                return Err(GpuError::Adapter("WGPU_ADAPTER_NAME is empty".into()));
            }
            let adapters = instance.enumerate_adapters(wgpu::Backends::VULKAN);
            let available: Vec<_> = adapters.iter().map(|adapter| adapter.get_info().name).collect();
            adapters.into_iter().find(|adapter| adapter.get_info().name.to_lowercase().contains(&filter))
                .ok_or_else(|| GpuError::Adapter(format!(
                    "no Vulkan adapter matches WGPU_ADAPTER_NAME={name:?}; available: {available:?}",
                )))?
        }
        Err(std::env::VarError::NotPresent) => {
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
                .map_err(|error| GpuError::Adapter(error.to_string()))?
        }
        Err(error) => return Err(GpuError::Adapter(format!("invalid WGPU_ADAPTER_NAME: {error}"))),
    };
    let info = adapter.get_info();
    if info.device_type == wgpu::DeviceType::Cpu {
        eprintln!("Vulkan adapter {} is a CPU device. Rendering and learning may be slower.", info.name);
    }
    let limits = wgpu::Limits::downlevel_defaults();
    if adapter.limits().max_storage_buffers_per_shader_stage < storage_buffers {
        return Err(GpuError::Device(format!(
            "adapter needs {storage_buffers} storage buffers per shader stage",
        )));
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("Mantis controller"),
        required_limits: wgpu::Limits { max_storage_buffers_per_shader_stage: storage_buffers, ..limits },
        ..Default::default()
    })).map_err(|error| GpuError::Device(error.to_string()))?;
    Ok((instance, info, device, queue))
}

pub(crate) fn read_device_result<const N: usize>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
) -> Result<[u8; N], GpuError> {
    with_device_readback(device, buffer, submission, |view| {
        let mut bytes = [0; N];
        bytes.copy_from_slice(view);
        bytes
    })
}

pub(crate) fn with_device_readback<T>(
    device: &wgpu::Device,
    buffer: &wgpu::Buffer,
    submission: wgpu::SubmissionIndex,
    read: impl FnOnce(&[u8]) -> T,
) -> Result<T, GpuError> {
    let slice = buffer.slice(..);
    let (sender, receiver) = mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = sender.send(result);
    });
    if let Err(error) = device.poll(wgpu::PollType::Wait {
        submission_index: Some(submission),
        timeout: Some(Duration::from_secs(10)),
    }) {
        buffer.unmap();
        return Err(GpuError::Poll(format!("{error:?}")));
    }
    let mapping = receiver.try_recv().map_err(|_| GpuError::MissingCallback)
        .and_then(|result| result.map_err(|error| GpuError::Map(error.to_string())));
    if let Err(error) = mapping {
        buffer.unmap();
        return Err(error);
    }

    let view = slice.get_mapped_range();
    let result = read(&view);
    drop(view);
    buffer.unmap();
    Ok(result)
}
