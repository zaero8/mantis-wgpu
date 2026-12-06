//! The sensor/controller contract used by the scripted and future GPU paths.

use crate::GrayFrame;
use mantis_world::{Action, Axis, Motion};
use std::{error::Error, fmt};

pub const FRAME_WIDTH: u32 = 65;
pub const FRAME_HEIGHT: u32 = 33;
pub const SENSOR_HEADER_BYTES: usize = 32;
pub const PIXEL_BYTES: usize = (FRAME_WIDTH * FRAME_HEIGHT) as usize;
pub const SENSOR_BYTES: usize = (SENSOR_HEADER_BYTES + PIXEL_BYTES + 3) & !3;
pub const INTENT_BYTES: usize = 16;

/// Pinhole grids with the same angular field of view. Each has a
/// central pixel on the optical axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SensorResolution {
    #[default]
    Baseline,
    Compact,
    High,
}

impl SensorResolution {
    pub const fn dimensions(self) -> [u32; 2] {
        match self {
            Self::Baseline => [FRAME_WIDTH, FRAME_HEIGHT],
            Self::Compact => [129, 65],
            Self::High => [513, 257],
        }
    }

    pub const fn focal_pixels(self) -> f64 {
        match self {
            Self::Baseline => 64.0,
            Self::Compact => 128.0,
            Self::High => 512.0,
        }
    }

    pub const fn pixel_count(self) -> usize {
        let [width, height] = self.dimensions();
        (width * height) as usize
    }

    pub const fn packet_bytes(self) -> usize {
        (SENSOR_HEADER_BYTES + self.pixel_count() + 3) & !3
    }

    /// Ratio of the angular sampling interval between baseline and sensor.
    pub(crate) const fn angular_scale(self) -> u32 {
        match self {
            Self::Baseline => 1,
            Self::Compact => 2,
            Self::High => 8,
        }
    }

    /// The larger frame uses a 129 by 65 grid for this comparison. The GPU
    /// reads that grid directly from the resident high-resolution image.
    pub(crate) const fn motion_stride(self) -> u32 {
        match self {
            Self::Baseline | Self::Compact => 1,
            Self::High => 4,
        }
    }
}


/// Restricted image metadata. Index and dimensions are for routing/layout.
/// Motion is in the previous body frame, in map units and radians.
pub struct SensorFrame<'a> {
    pub state_tick: u64,
    pub image: &'a GrayFrame,
    pub relative_motion: Option<&'a Motion>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intent {
    Wait,
    Forward,
    Left,
    Right,
}

impl Intent {
    pub fn action(self) -> Action {
        match self {
            Self::Wait => Action::Wait,
            Self::Forward => Action::Move { forward: Axis::Positive, strafe: Axis::Neutral },
            Self::Left => Action::Move { forward: Axis::Neutral, strafe: Axis::Negative },
            Self::Right => Action::Move { forward: Axis::Neutral, strafe: Axis::Positive },
        }
    }

    fn code(self) -> u32 {
        match self {
            Self::Wait => 0,
            Self::Forward => 1,
            Self::Left => 2,
            Self::Right => 3,
        }
    }

    fn decode(code: u32) -> Result<Self, ProtocolError> {
        match code {
            0 => Ok(Self::Wait),
            1 => Ok(Self::Forward),
            2 => Ok(Self::Left),
            3 => Ok(Self::Right),
            code => Err(ProtocolError::InvalidIntent(code)),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntentPacket {
    pub from_tick: u64,
    pub intent: Intent,
}

impl IntentPacket {
    pub fn encode(self) -> [u8; INTENT_BYTES] {
        let mut bytes = [0; INTENT_BYTES];
        bytes[..8].copy_from_slice(&self.from_tick.to_le_bytes());
        bytes[8..12].copy_from_slice(&self.intent.code().to_le_bytes());
        bytes
    }

    pub fn decode(bytes: &[u8], from_tick: u64) -> Result<Self, ProtocolError> {
        let bytes: &[u8; INTENT_BYTES] = bytes.try_into().map_err(|_| ProtocolError::IntentSize)?;
        let observed = u64::from_le_bytes(bytes[..8].try_into().expect("fixed-width tick"));
        if observed != from_tick {
            return Err(ProtocolError::WrongTick { expected: from_tick, observed });
        }
        if bytes[12..] != [0; 4] {
            return Err(ProtocolError::ReservedWord);
        }
        let code = u32::from_le_bytes(bytes[8..12].try_into().expect("fixed-width intent"));
        Ok(Self { from_tick, intent: Intent::decode(code)? })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolError {
    ImageSize,
    SensorBufferSize,
    Motion,
    IntentSize,
    InvalidIntent(u32),
    ReservedWord,
    WrongTick { expected: u64, observed: u64 },
}

impl fmt::Display for ProtocolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ImageSize => f.write_str("frame dimensions do not match the selected sensor"),
            Self::SensorBufferSize => f.write_str("sensor buffer length does not match its packet format"),
            Self::Motion => f.write_str("sensor motion contains a nonfinite value"),
            Self::IntentSize => f.write_str("unexpected GPU intention packet size"),
            Self::InvalidIntent(code) => write!(f, "unknown intention code {code}"),
            Self::ReservedWord => f.write_str("intention reserved word has a nonzero value"),
            Self::WrongTick { expected, observed } => {
                write!(f, "intention for tick {observed} arrived during tick {expected}")
            }
        }
    }
}

impl Error for ProtocolError {}

/// 32-byte little-endian header with tick, dimensions, and achieved
/// forward/up/right translation and yaw change, followed by packed luminance.
pub fn encode_sensor(
    frame: SensorFrame<'_>,
    bytes: &mut [u8; SENSOR_BYTES],
) -> Result<(), ProtocolError> {
    encode_sensor_for(SensorResolution::Baseline, frame, bytes)
}

pub fn encode_sensor_for(
    resolution: SensorResolution,
    frame: SensorFrame<'_>,
    bytes: &mut [u8],
) -> Result<(), ProtocolError> {
    let [width, height] = resolution.dimensions();
    if frame.image.width() != width || frame.image.height() != height {
        return Err(ProtocolError::ImageSize);
    }
    if bytes.len() != resolution.packet_bytes() {
        return Err(ProtocolError::SensorBufferSize);
    }
    bytes[..SENSOR_HEADER_BYTES].copy_from_slice(&sensor_header(resolution, frame.state_tick, frame.relative_motion)?);
    let payload_end = SENSOR_HEADER_BYTES + resolution.pixel_count();
    bytes[SENSOR_HEADER_BYTES..payload_end].copy_from_slice(frame.image.pixels());
    bytes[payload_end..].fill(0);
    Ok(())
}

pub(crate) fn sensor_header(
    resolution: SensorResolution, tick: u64, relative_motion: Option<&Motion>,
) -> Result<[u8; SENSOR_HEADER_BYTES], ProtocolError> {
    let [width, height] = resolution.dimensions();
    let motion = relative_motion.map_or([0.0; 4], |motion| {
        let translation = motion.achieved_body;
        [translation.x as f32, translation.y as f32, translation.z as f32, motion.yaw_delta as f32]
    });
    if !motion.iter().all(|axis| axis.is_finite()) {
        return Err(ProtocolError::Motion);
    }

    let mut bytes = [0; SENSOR_HEADER_BYTES];
    bytes[..8].copy_from_slice(&tick.to_le_bytes());
    bytes[8..12].copy_from_slice(&width.to_le_bytes());
    bytes[12..16].copy_from_slice(&height.to_le_bytes());
    for (field, axis) in bytes[16..SENSOR_HEADER_BYTES].chunks_exact_mut(4).zip(motion) {
        field.copy_from_slice(&axis.to_le_bytes());
    }
    Ok(bytes)
}

pub fn scripted_intent(tick: u64) -> IntentPacket {
    let intent = match tick % 8 {
        0..=3 | 5 => Intent::Forward,
        4 => Intent::Right,
        6 => Intent::Left,
        _ => Intent::Wait,
    };
    IntentPacket { from_tick: tick, intent }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_observation_has_no_room_for_privileged_fields() {
        let mut frame = GrayFrame::new([FRAME_WIDTH, FRAME_HEIGHT]).unwrap();
        frame.pixels_mut().fill(91);
        let mut bytes = [255; SENSOR_BYTES];
        encode_sensor(SensorFrame { state_tick: 17, image: &frame, relative_motion: None }, &mut bytes)
            .unwrap();
        assert_eq!(&bytes[..8], &17_u64.to_le_bytes());
        assert_eq!(&bytes[16..32], &[0; 16]);
        assert_eq!(&bytes[32..32 + PIXEL_BYTES], frame.pixels());
        assert_eq!(&bytes[32 + PIXEL_BYTES..], &[0; 3]);
    }

    #[test]
    fn high_resolution_packet_matches_frame_and_has_aligned_storage() {
        let mode = SensorResolution::High;
        let mut frame = GrayFrame::new(mode.dimensions()).unwrap();
        frame.pixels_mut().fill(23);
        let input = || SensorFrame { state_tick: 5, image: &frame, relative_motion: None };
        let mut bytes = vec![0; mode.packet_bytes()];
        encode_sensor_for(mode, input(), &mut bytes).unwrap();
        assert_eq!(mode.pixel_count(), 131_841);
        assert_eq!(bytes.len(), 131_876);
        assert_eq!(bytes[8..12], 513_u32.to_le_bytes());
        assert_eq!(bytes[12..16], 257_u32.to_le_bytes());
        assert_eq!(&bytes[32..32 + mode.pixel_count()], frame.pixels());
        assert_eq!(&bytes[mode.packet_bytes() - 3..], &[0, 0, 0]);
        assert_eq!(
            encode_sensor_for(SensorResolution::Baseline, input(), &mut bytes),
            Err(ProtocolError::ImageSize),
        );
    }

    #[test]
    fn stale_and_invalid_intentions_are_rejected() {
        let mut bytes = scripted_intent(4).encode();
        assert_eq!(IntentPacket::decode(&bytes, 4).unwrap().intent, Intent::Right);
        assert_eq!(IntentPacket::decode(&bytes, 5), Err(ProtocolError::WrongTick { expected: 5, observed: 4 }));
        bytes[8..12].copy_from_slice(&99_u32.to_le_bytes());
        assert_eq!(IntentPacket::decode(&bytes, 4), Err(ProtocolError::InvalidIntent(99)));
    }
}
