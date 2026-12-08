//! WGSL controller using the same sensor and intention packets as the scripted path.

use crate::controller::{
    sensor_header, IntentPacket, ProtocolError, SensorFrame, SensorResolution, INTENT_BYTES, SENSOR_HEADER_BYTES,
};
use crate::gpu::{connect_device, read_device_result, with_device_readback, GpuError};
use crate::lif::{
    bounded_depth, valid_learning_rate, Population, Weights, DEFAULT_DEPTH_RANGE,
    LEARNING_RATE, MAX_INVERSE_DEPTH, REFERENCE_DEPTH,
};
use crate::GrayFrame;
use mantis_cpu_renderer::Camera;
use mantis_wgpu_renderer::{extent, DrawStats, RasterRenderer, Scene, Shading, LUMA_FORMAT};
use mantis_world::Motion;
use std::sync::Arc;

const WORKGROUP_SIZE: u32 = 64;
const RESULT_BYTES: usize = 32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DepthStatus {
    Primed,
    InvalidProbe,
    Estimate,
    InvalidReadout,
    Silent,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prediction {
    pub packet: IntentPacket,
    pub depth: Option<f32>,
    pub status: DepthStatus,
}

struct Feedback {
    tick: u64,
    inverse_depth: f32,
    norm: f32,
}

struct Stage {
    pipeline: wgpu::ComputePipeline,
    groups: Vec<wgpu::BindGroup>,
}

impl Stage {
    fn new(
        device: &wgpu::Device,
        module: &wgpu::ShaderModule,
        entry: &str,
        groups: &[&[wgpu::BindGroupEntry<'_>]],
        constants: &[(&str, f64)],
    ) -> Self {
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(entry),
            layout: None,
            module,
            entry_point: Some(entry),
            compilation_options: wgpu::PipelineCompilationOptions { constants, ..Default::default() },
            cache: None,
        });
        let layout = pipeline.get_bind_group_layout(0);
        let groups = groups.iter().map(|bindings| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(entry),
                layout: &layout,
                entries: bindings,
            })
        }).collect();
        Self { pipeline, groups }
    }

    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, group: usize, workgroups: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.groups[group], &[]);
        pass.dispatch_workgroups(workgroups, 1, 1);
    }
}

/// Device-local copy of the state for one completed observation.
pub struct LifCheckpoint {
    owner: Arc<()>,
    weights_version: u64,
    tick: u64,
    previous: wgpu::Texture,
    cells: wgpu::Buffer,
    output: wgpu::Buffer,
}

pub struct LifGpu {
    _instance: wgpu::Instance,
    info: wgpu::AdapterInfo,
    device: wgpu::Device,
    queue: wgpu::Queue,
    slots: [wgpu::Texture; 2],
    views: [wgpu::TextureView; 2],
    observation: wgpu::Buffer,
    raster: Option<RasterRenderer>,
    last_draws: DrawStats,
    control: wgpu::Buffer,
    cells: wgpu::Buffer,
    weights: wgpu::Buffer,
    output: wgpu::Buffer,
    feedback: wgpu::Buffer,
    readback: wgpu::Buffer,
    sense: Stage,
    integrate: Stage,
    decide: Stage,
    learn: Stage,
    resolution: SensorResolution,
    population: Population,
    depth_range: f32,
    sense_workgroups: u32,
    workgroups: u32,
    slot: usize,
    last_tick: Option<u64>,
    pending_feedback: Option<Feedback>,
    owner: Arc<()>,
    weights_version: u64,
    faulted: bool,
}

impl LifGpu {
    pub fn connect(initial_weights: &Weights) -> Result<Self, GpuError> {
        Self::connect_for(initial_weights, SensorResolution::Baseline)
    }

    pub fn connect_for(initial_weights: &Weights, resolution: SensorResolution) -> Result<Self, GpuError> {
        Self::connect_population(initial_weights, resolution, Population::Baseline)
    }

    pub fn connect_population(
        initial_weights: &[f32],
        resolution: SensorResolution,
        population: Population,
    ) -> Result<Self, GpuError> {
        let neurons = population.neurons();
        if !population.supports(resolution) || initial_weights.len() != neurons + 1 {
            return Err(GpuError::Device("LIF population, sensor, or weight count mismatch".into()));
        }
        if initial_weights.iter().any(|weight| !weight.is_finite()) {
            return Err(GpuError::Device("nonfinite initial LIF weight".into()));
        }
        let (instance, info, device, queue) = connect_device(5)?;
        let tiles = population.tiles(resolution);
        let channel_centers = population.channel_centers();
        let channels = channel_centers.len();
        let features_count = neurons / channels;
        let sense_workgroups = (features_count as u32 / 2 + 1).div_ceil(WORKGROUP_SIZE);
        let workgroups = (neurons as u32).div_ceil(WORKGROUP_SIZE);
        let bank_bytes = 3 * neurons * 4;
        let limits = device.limits();
        if (bank_bytes as u64) > limits.max_buffer_size
            || (bank_bytes as u64) > u64::from(limits.max_storage_buffer_binding_size)
            || sense_workgroups > limits.max_compute_workgroups_per_dimension
            || (neurons as u32 + 1).div_ceil(WORKGROUP_SIZE) > limits.max_compute_workgroups_per_dimension
        {
            return Err(GpuError::Device("LIF population exceeds device buffer or dispatch limits".into()));
        }
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mantis LIF"),
            source: wgpu::ShaderSource::Wgsl(include_str!("lif.wgsl").into()),
        });
        let make = |label, size: usize, usage| device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size: size as u64, usage, mapped_at_creation: false,
        });
        let storage = wgpu::BufferUsages::STORAGE;
        let writable = storage | wgpu::BufferUsages::COPY_DST;
        let checkpointable = writable | wgpu::BufferUsages::COPY_SRC;
        let slots = [
            frame_texture(&device, resolution, "LIF frame A"),
            frame_texture(&device, resolution, "LIF frame B"),
        ];
        let [first, second] = &slots;
        let views = [first.create_view(&Default::default()), second.create_view(&Default::default())];
        let observation = make("LIF observation and readout bounds", SENSOR_HEADER_BYTES + 8, writable);
        let control = make("LIF history, sampling and channel centers", (3 + channels) * 4, writable);
        let features = make("LIF motion channels", (features_count + channels + 1) * 4, storage);
        let cells = make("LIF membrane and traces", bank_bytes, checkpointable);
        let weights = make("LIF trained readout", (neurons + 1) * 4, checkpointable);
        let tile_buffer = make("LIF motion tiles", tiles.len() * 16, writable);
        let partials = make("LIF readout partial sums", workgroups as usize * 16, storage);
        let output = make("LIF intention, depth and phase", RESULT_BYTES, checkpointable);
        let feedback = make("LIF supervised update", 4, writable);
        let readback = make("LIF readback", RESULT_BYTES,
            wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);

        let sense_group = |slot: usize| [
            buffer(0, &observation), texture(1, &views[slot ^ 1]), buffer(2, &control),
            buffer(3, &features), buffer(8, &tile_buffer), texture(10, &views[slot]),
        ];
        let constants = [("BODY_CHANNELS", channels as f64)];
        let sense = Stage::new(&device, &shader, "sense", &[&sense_group(0), &sense_group(1)], &constants);
        let integrate = Stage::new(&device, &shader, "integrate", &[
            &[buffer(3, &features), buffer(4, &cells), buffer(5, &weights), buffer(9, &partials)],
        ], &constants);
        let decide = Stage::new(&device, &shader, "decide", &[
            &[buffer(0, &observation), buffer(4, &cells), buffer(5, &weights), buffer(6, &output), buffer(9, &partials)],
        ], &[]);
        let learn = Stage::new(&device, &shader, "learn", &[&[buffer(4, &cells), buffer(5, &weights), buffer(7, &feedback)]], &[]);
        if let Some(error) = pollster::block_on(device.pop_error_scope()) {
            return Err(GpuError::Device(format!("LIF pipeline validation: {error}")));
        }

        let bytes: Vec<_> = initial_weights.iter().flat_map(|weight| weight.to_le_bytes()).collect();
        queue.write_buffer(&weights, 0, &bytes);
        let tile_bytes: Vec<_> = tiles.iter().flatten().flat_map(|value| value.to_le_bytes()).collect();
        queue.write_buffer(&tile_buffer, 0, &tile_bytes);
        let control_bytes: Vec<_> = [0, resolution.angular_scale(), population.stride(resolution)].into_iter()
            .chain(channel_centers.iter().map(|center| center.to_bits()))
            .flat_map(u32::to_le_bytes).collect();
        queue.write_buffer(&control, 0, &control_bytes);
        let mut controller = Self {
            _instance: instance, info, device, queue, slots, views, observation,
            raster: None, last_draws: DrawStats::default(), control, cells, weights, output, feedback, readback,
            sense, integrate, decide, learn,
            resolution, population, depth_range: DEFAULT_DEPTH_RANGE, sense_workgroups, workgroups, slot: 0, last_tick: None,
            pending_feedback: None, owner: Arc::new(()), weights_version: 0, faulted: false,
        };
        controller.set_depth_range(DEFAULT_DEPTH_RANGE);
        controller.reset();
        Ok(controller)
    }

    fn set_depth_range(&mut self, range: f32) {
        self.depth_range = range;
        let mut bytes = [0; 8];
        bytes[..4].copy_from_slice(&(REFERENCE_DEPTH / range).to_le_bytes());
        bytes[4..].copy_from_slice(&MAX_INVERSE_DEPTH.to_le_bytes());
        self.queue.write_buffer(&self.observation, SENSOR_HEADER_BYTES as u64, &bytes);
    }

    pub fn adapter_info(&self) -> &wgpu::AdapterInfo {
        &self.info
    }

    pub fn attach_raster(
        &mut self, scene: Scene, range: f32, background: u8, shading: Shading, pvs: bool,
    ) -> Result<(), GpuError> {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let renderer = RasterRenderer::new(
            &self.device, &self.queue, scene, self.resolution.dimensions(), range, background, shading, pvs,
        );
        if let Some(error) = pollster::block_on(self.device.pop_error_scope()) {
            return Err(GpuError::Device(format!("raster pipeline validation: {error}")));
        }
        self.raster = Some(renderer.map_err(|error| GpuError::Device(error.to_string()))?);
        self.set_depth_range(range);
        self.owner = Arc::new(());
        self.reset();
        Ok(())
    }

    pub fn last_draws(&self) -> DrawStats {
        self.last_draws
    }

    /// Explicit screenshot capture. Uses the spare current slot and preserves
    /// the preceding observation used by the controller.
    pub fn capture_raster(&mut self, camera: Camera, frame: &mut GrayFrame) -> Result<(), GpuError> {
        self.capture_raster_with_brush_x(camera, frame, 0.0)
    }

    pub fn capture_raster_with_brush_x(
        &mut self, camera: Camera, frame: &mut GrayFrame, brush_x: f32,
    ) -> Result<(), GpuError> {
        self.check_ready()?;
        let dimensions = self.resolution.dimensions();
        let [width, height] = dimensions;
        if [frame.width(), frame.height()] != dimensions {
            return Err(ProtocolError::ImageSize.into());
        }
        let stride = width.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster screenshot"),
            size: u64::from(stride) * u64::from(height),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let renderer = self.raster.as_mut().ok_or_else(|| GpuError::Device("attach a raster scene first".into()))?;
        renderer.record_with_brush_x(&self.queue, &mut encoder, camera, &self.views[self.slot], brush_x)
            .map_err(|error| GpuError::Device(error.to_string()))?;
        encoder.copy_texture_to_buffer(
            self.slots[self.slot].as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0, bytes_per_row: Some(stride), rows_per_image: Some(height),
                },
            },
            extent(dimensions),
        );
        let submission = self.queue.submit([encoder.finish()]);
        with_device_readback(&self.device, &readback, submission, |bytes| {
            for (line, row) in frame.pixels_mut().chunks_exact_mut(width as usize).zip(bytes.chunks_exact(stride as usize)) {
                line.copy_from_slice(&row[..width as usize]);
            }
        })
    }

    /// Count feedback submissions since this controller was created.
    pub fn training_updates(&self) -> u64 {
        self.weights_version
    }

    /// Read the model parameters after all queued feedback has completed.
    /// This uses an independent readback after a failed observation exchange.
    pub fn read_weights(&self) -> Result<Vec<f32>, GpuError> {
        let size = self.weights.size();
        let readback = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("LIF weights readback"),
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_buffer_to_buffer(&self.weights, 0, &readback, 0, size);
        let submission = self.queue.submit([encoder.finish()]);
        with_device_readback(&self.device, &readback, submission, |bytes| {
            bytes.chunks_exact(4).map(|weight| {
                f32::from_le_bytes(weight.try_into().expect("four-byte weight"))
            }).collect()
        })
    }

    /// Start a new trial with the currently trained readout.
    pub fn reset(&mut self) {
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.clear_buffer(&self.cells, 0, None);
        encoder.clear_buffer(&self.output, 0, None);
        self.queue.submit([encoder.finish()]);
        self.last_tick = None;
        self.pending_feedback = None;
        self.slot = 0;
        self.last_draws = DrawStats::default();
        self.faulted = false;
    }

    pub fn checkpoint(&self) -> Result<LifCheckpoint, GpuError> {
        self.check_ready()?;
        let tick = self.last_tick.ok_or_else(|| GpuError::Device("prime LIF before taking a checkpoint".into()))?;
        let make = |label, size| self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label), size, mapped_at_creation: false,
            usage: wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        });
        let previous = frame_texture(&self.device, self.resolution, "LIF checkpoint image");
        let cells = make("Checkpoint membrane and traces", self.cells.size());
        let output = make("Checkpoint motor phase", RESULT_BYTES as u64);
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_texture(
            self.slots[self.slot ^ 1].as_image_copy(), previous.as_image_copy(),
            extent(self.resolution.dimensions()),
        );
        encoder.copy_buffer_to_buffer(&self.cells, 0, &cells, 0, self.cells.size());
        encoder.copy_buffer_to_buffer(&self.output, 0, &output, 0, RESULT_BYTES as u64);
        self.queue.submit([encoder.finish()]);
        Ok(LifCheckpoint {
            owner: Arc::clone(&self.owner), weights_version: self.weights_version,
            tick, previous, cells, output,
        })
    }

    /// Restore a sibling's common decision point while keeping weights frozen.
    pub fn restore(&mut self, checkpoint: &LifCheckpoint) -> Result<(), GpuError> {
        if !Arc::ptr_eq(&self.owner, &checkpoint.owner) {
            return Err(GpuError::Device("LIF checkpoint belongs to a different controller".into()));
        }
        if self.weights_version != checkpoint.weights_version {
            return Err(GpuError::Device("LIF checkpoint predates the current weight version".into()));
        }
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        encoder.copy_texture_to_texture(
            checkpoint.previous.as_image_copy(), self.slots[0].as_image_copy(),
            extent(self.resolution.dimensions()),
        );
        encoder.copy_buffer_to_buffer(&checkpoint.cells, 0, &self.cells, 0, self.cells.size());
        encoder.copy_buffer_to_buffer(&checkpoint.output, 0, &self.output, 0, RESULT_BYTES as u64);
        self.queue.submit([encoder.finish()]);
        self.slot = 1;
        self.last_tick = Some(checkpoint.tick);
        self.pending_feedback = None;
        self.faulted = false;
        Ok(())
    }

    fn check_ready(&self) -> Result<(), GpuError> {
        if self.faulted {
            return Err(GpuError::Device("reset or restore the LIF controller after a failed dispatch".into()));
        }
        Ok(())
    }

    pub fn exchange(&mut self, sensor: SensorFrame<'_>) -> Result<Prediction, GpuError> {
        if [sensor.image.width(), sensor.image.height()] != self.resolution.dimensions() {
            return Err(ProtocolError::ImageSize.into());
        }
        self.exchange_observation(sensor.state_tick, sensor.relative_motion, Image::Cpu(sensor.image))
    }

    pub fn exchange_raster(
        &mut self, tick: u64, motion: Option<&Motion>, camera: Camera,
    ) -> Result<Prediction, GpuError> {
        self.exchange_raster_with_brush_x(tick, motion, camera, 0.0)
    }

    pub fn exchange_raster_with_brush_x(
        &mut self, tick: u64, motion: Option<&Motion>, camera: Camera, brush_x: f32,
    ) -> Result<Prediction, GpuError> {
        self.exchange_observation(tick, motion, Image::Raster { camera, brush_x })
    }

    fn exchange_observation(
        &mut self, tick: u64, motion: Option<&Motion>, image: Image<'_>,
    ) -> Result<Prediction, GpuError> {
        self.check_ready()?;
        if let Some(previous) = self.last_tick {
            if previous.checked_add(1) != Some(tick) {
                return Err(GpuError::Device("LIF frames must be ordered; reset before a new trial".into()));
            }
        }
        let header = sensor_header(self.resolution, tick, motion)?;
        self.pending_feedback = None;
        self.faulted = true;

        self.queue.write_buffer(&self.observation, 0, &header);
        let has_history = u32::from(self.last_tick.is_some());
        self.queue.write_buffer(&self.control, 0, &has_history.to_le_bytes());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        let dimensions = self.resolution.dimensions();
        match image {
            Image::Cpu(frame) => self.queue.write_texture(
                self.slots[self.slot].as_image_copy(), frame.pixels(),
                wgpu::TexelCopyBufferLayout {
                    offset: 0, bytes_per_row: Some(dimensions[0]), rows_per_image: Some(dimensions[1]),
                },
                extent(dimensions),
            ),
            Image::Raster { camera, brush_x } => {
                let renderer = self.raster.as_mut().ok_or_else(|| GpuError::Device("attach a raster scene first".into()))?;
                self.last_draws = renderer.record_with_brush_x(&self.queue, &mut encoder, camera, &self.views[self.slot], brush_x)
                    .map_err(|error| GpuError::Device(error.to_string()))?;
            }
        }
        self.sense.dispatch(&mut encoder, self.slot, self.sense_workgroups);
        self.integrate.dispatch(&mut encoder, 0, self.workgroups);
        self.decide.dispatch(&mut encoder, 0, 1);
        encoder.copy_buffer_to_buffer(&self.output, 0, &self.readback, 0, RESULT_BYTES as u64);
        let submission = self.queue.submit([encoder.finish()]);
        let bytes = read_device_result::<RESULT_BYTES>(&self.device, &self.readback, submission)?;
        let packet = IntentPacket::decode(&bytes[..INTENT_BYTES], tick)?;
        let word = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().expect("valid output word"));
        let inverse_depth = f32::from_bits(word(16));
        let mut status = match word(20) {
            0 => DepthStatus::Primed,
            1 => DepthStatus::InvalidProbe,
            2 => DepthStatus::Estimate,
            3 => DepthStatus::InvalidReadout,
            4 => DepthStatus::Silent,
            _ => return Err(GpuError::Device("invalid LIF depth status".into())),
        };
        let norm = f32::from_bits(word(24));
        if !norm.is_finite() || norm < 1.0 {
            return Err(GpuError::Device("invalid LIF trace norm".into()));
        }
        let depth = if status == DepthStatus::Estimate {
            let depth = bounded_depth(inverse_depth, self.depth_range);
            if depth.is_none() {
                status = DepthStatus::InvalidReadout;
            }
            depth
        } else {
            None
        };
        if inverse_depth.abs() <= MAX_INVERSE_DEPTH
            && matches!(status, DepthStatus::Estimate | DepthStatus::InvalidReadout)
        {
            self.pending_feedback = Some(Feedback { tick, inverse_depth, norm });
        }
        self.slot ^= 1;
        self.last_tick = Some(tick);
        self.faulted = false;
        Ok(Prediction { packet, depth, status })
    }

    /// Apply one separately supplied supervisor label to the last valid probe.
    /// The GPU update buffer contains a normalized residual and no geometry.
    pub fn apply_feedback(&mut self, tick: u64, reference_depth: f32) -> Result<bool, GpuError> {
        self.apply_feedback_with_rate(tick, reference_depth, LEARNING_RATE)
    }

    pub fn apply_feedback_with_rate(
        &mut self, tick: u64, reference_depth: f32, learning_rate: f32,
    ) -> Result<bool, GpuError> {
        self.check_ready()?;
        if !valid_learning_rate(learning_rate) {
            return Err(GpuError::Device("LIF learning rate must be between 0 and 2, exclusive".into()));
        }
        if self.last_tick != Some(tick) {
            return Err(GpuError::Device("LIF feedback belongs to a different tick".into()));
        }
        if !reference_depth.is_finite() || reference_depth <= 0.0 {
            return Err(GpuError::Device("invalid LIF reference depth".into()));
        }
        let Some(feedback) = self.pending_feedback.as_ref() else {
            return Ok(false);
        };
        if feedback.tick != tick {
            return Err(GpuError::Device("stale LIF feedback".into()));
        }
        let scale = learning_rate * (REFERENCE_DEPTH / reference_depth - feedback.inverse_depth) / feedback.norm;
        if !scale.is_finite() {
            return Err(GpuError::Device("nonfinite LIF feedback residual".into()));
        }
        let next_version = self.weights_version.checked_add(1)
            .ok_or_else(|| GpuError::Device("LIF weight version overflow".into()))?;
        self.queue.write_buffer(&self.feedback, 0, &scale.to_le_bytes());
        let mut encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        // The bias lives after the last unit and needs its own learning invocation.
        let learning_groups = (self.population.neurons() as u32 + 1).div_ceil(WORKGROUP_SIZE);
        self.learn.dispatch(&mut encoder, 0, learning_groups);
        self.queue.submit([encoder.finish()]);
        self.pending_feedback = None;
        self.weights_version = next_version;
        Ok(true)
    }
}

enum Image<'a> {
    Cpu(&'a GrayFrame),
    Raster { camera: Camera, brush_x: f32 },
}

fn buffer(binding: u32, resource: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: resource.as_entire_binding() }
}

fn texture(binding: u32, view: &wgpu::TextureView) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding, resource: wgpu::BindingResource::TextureView(view) }
}

fn frame_texture(device: &wgpu::Device, resolution: SensorResolution, label: &str) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: extent(resolution.dimensions()),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LUMA_FORMAT,
        usage: wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}
