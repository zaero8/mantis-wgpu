use crate::{
    Arena, DepthLabel, SensorSettings,
    controller::Intent,
    lif_gpu::{LifGpu, Prediction},
    raster::Scene,
};
use mantis_world::{Vec3, WorldConfig};
use std::{error::Error, io, ops::Range};

const TRAIN: &[u8] = include_bytes!("../fixtures/vision_hall_train.bsp");
const HELD_OUT: &[u8] = include_bytes!("../fixtures/vision_hall_eval.bsp");
const OFFSETS: [f64; 3] = [0.0, -12.0, 12.0];
const BRUSH_POSITIONS: [i16; 5] = [-8, -4, 0, 4, 8];
const HULL_1_HALF_WIDTH: f32 = 16.0;

#[derive(Clone, Copy)]
#[doc(hidden)]
pub enum Split {
    Train,
    HeldOut,
}

impl Split {
    fn bsp(self) -> &'static [u8] {
        match self {
            Self::Train => TRAIN,
            Self::HeldOut => HELD_OUT,
        }
    }

    fn depths(self) -> &'static [f64] {
        match self {
            Self::Train => &[28.0, 36.0, 44.0, 52.0, 64.0, 80.0, 96.0, 112.0, 128.0],
            Self::HeldOut => &[32.0, 40.0, 56.0, 72.0, 88.0, 104.0, 120.0, 136.0],
        }
    }

    fn panels(self) -> &'static [(f64, f64)] {
        match self {
            Self::Train => &[(112.0, -144.0), (192.0, -48.0), (144.0, 48.0), (224.0, 144.0)],
            Self::HeldOut => &[(256.0, 0.0)],
        }
    }

    fn brush(self) -> Brush {
        match self {
            Self::Train => Brush { x_bounds: [224.0, 236.0], faces: 24..30 },
            Self::HeldOut => Brush { x_bounds: [256.0, 268.0], faces: 6..12 },
        }
    }

    fn len(self) -> u64 {
        (self.depths().len() * self.panels().len() * OFFSETS.len() * 2) as u64
    }

    fn case(self, episode: u64) -> Probe {
        let mut index = (episode % self.len()) as usize;
        if matches!(self, Self::Train) {
            // 37 is coprime to 216. Interleave near and far probes while visiting every case.
            index = index * 37 % self.len() as usize;
        }
        let intent = [Intent::Left, Intent::Right][index % 2];
        index /= 2;
        let (x, z) = self.panels()[index % self.panels().len()];
        index /= self.panels().len();
        let depth = self.depths()[index % self.depths().len()];
        let offset = OFFSETS[index / self.depths().len()];
        Probe { position: Vec3::new(x - depth, 24.03125, z + offset), intent }
    }
}

struct Probe {
    position: Vec3,
    intent: Intent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Motion {
    Static,
    Moving,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Control {
    #[default]
    Normal,
    NoMotion,
    ReversedMotion,
    Shuffled,
}

struct Brush {
    x_bounds: [f32; 2],
    faces: Range<usize>,
}

impl Brush {
    // The fixture BSP trees already combine the panel and room. Translating
    // its two X planes and their hull-1 counterparts preserves that union.
    fn posed_bsp(&self, bytes: &[u8], shift: i16) -> io::Result<Vec<u8>> {
        let invalid = || io::Error::new(io::ErrorKind::InvalidData, "invalid hall brush planes");
        let mut posed = bytes.to_vec();
        let field = |word: &[u8]| u32::from_le_bytes(word.try_into().expect("four-byte plane field"));
        let directory = posed.get(12..20).ok_or_else(invalid)?;
        let offset = field(&directory[..4]) as usize;
        let length = field(&directory[4..]) as usize;
        let end = offset.checked_add(length).ok_or_else(invalid)?;
        let planes = posed.get_mut(offset..end).ok_or_else(invalid)?;
        if !planes.len().is_multiple_of(20) {
            return Err(invalid());
        }
        let [min, max] = self.x_bounds;
        let bounds = [(1.0, min), (-1.0, -max),
            (1.0, min - HULL_1_HALF_WIDTH), (-1.0, -(max + HULL_1_HALF_WIDTH))];
        let mut seen = [false; 4];
        for plane in planes.chunks_exact_mut(20) {
            let [nx, ny, nz, distance]: [f32; 4] = std::array::from_fn(|i| {
                f32::from_bits(field(&plane[i * 4..i * 4 + 4]))
            });
            if ny != 0.0 || nz != 0.0 {
                continue;
            }
            if let Some(index) = bounds.iter().position(|&bound| bound == (nx, distance)) {
                if seen[index] {
                    return Err(invalid());
                }
                seen[index] = true;
                let translated = distance + nx * f32::from(shift);
                plane[12..16].copy_from_slice(&translated.to_le_bytes());
            }
        }
        if !seen.into_iter().all(|found| found) {
            return Err(invalid());
        }
        Ok(posed)
    }
}

struct Pose {
    arena: Arena,
    brush_x: i16,
}

#[doc(hidden)]
pub struct Hall {
    split: Split,
    motion: Motion,
    poses: Vec<Pose>,
}

impl Hall {
    pub fn prepare(split: Split, motion: Motion, config: WorldConfig) -> Result<Self, Box<dyn Error>> {
        let poses = match motion {
            Motion::Static => vec![Pose { arena: Arena::prepare(split.bsp(), config)?, brush_x: 0 }],
            Motion::Moving => {
                let brush = split.brush();
                BRUSH_POSITIONS.into_iter().map(|brush_x| {
                    let arena = Arena::prepare(brush.posed_bsp(split.bsp(), brush_x)?, config)?;
                    Ok(Pose { arena, brush_x })
                }).collect::<Result<Vec<_>, Box<dyn Error>>>()?
            }
        };
        Ok(Self { split, motion, poses })
    }

    pub fn scene(&self) -> Result<Scene, Box<dyn Error>> {
        let mut scene = Scene::from_bsp29(self.split.bsp(), None)?;
        if self.motion == Motion::Moving {
            let brush = self.split.brush();
            scene.mark_translating_faces(brush.faces, brush.x_bounds)?;
        }
        Ok(scene)
    }

    pub fn len(&self) -> u64 {
        self.split.len() * self.poses.len() as u64
    }

    fn scenario(&self, episode: u64) -> (&Pose, Probe) {
        let positions = self.poses.len() as u64;
        let sample = (episode / positions) % self.split.len();
        let step = episode % positions;
        let pose_index = if sample.is_multiple_of(2) { step } else { positions - 1 - step };
        // Each pose sees every probe. Offset their orders so consecutive pairs
        // share the brush trajectory without repeating one camera pose.
        let probe = self.split.case(sample + 13 * pose_index);
        (&self.poses[pose_index as usize], probe)
    }

    pub fn observe(
        &self, settings: SensorSettings, gpu: &mut LifGpu, episode: u64,
    ) -> Result<Sample, Box<dyn Error>> {
        self.observe_controlled(settings, gpu, episode, Control::Normal)
    }

    pub fn observe_controlled(
        &self, settings: SensorSettings, gpu: &mut LifGpu, episode: u64, control: Control,
    ) -> Result<Sample, Box<dyn Error>> {
        let (pose, probe) = self.scenario(episode);
        let arena = &pose.arena;
        let brush_x = f32::from(pose.brush_x);
        let observer = arena.observer(settings, |_| 0)?;
        let start = arena.world().spawn(probe.position, 0.0)?;
        let previous_camera = if control == Control::Shuffled {
            let other = self.scenario((episode % self.len() + self.len() / 2) % self.len()).1;
            observer.camera(&arena.world().spawn(other.position, 0.0)?)?
        } else {
            observer.camera(&start)?
        };
        gpu.reset();
        gpu.exchange_raster_with_brush_x(start.tick(), None, previous_camera, brush_x)?;
        let moved = arena.world().step(&start, probe.intent.action())?;
        let mut supplied_motion = moved.motion.clone();
        if control == Control::ReversedMotion {
            supplied_motion.achieved_body.z = -supplied_motion.achieved_body.z;
        }
        let motion = (control != Control::NoMotion).then_some(&supplied_motion);
        let prediction = gpu.exchange_raster_with_brush_x(
            moved.next.tick(), motion, observer.camera(&moved.next)?, brush_x,
        )?;
        let reference = match arena.evaluator().center_depth(&moved.next, settings.range)? {
            DepthLabel::Surface { axial_map_units } => axial_map_units,
            DepthLabel::Miss => return Err(format!("hall probe {} has no center-ray surface", episode % self.len()).into()),
        };
        Ok(Sample {
            prediction,
            spawn: probe.position,
            right: moved.motion.achieved_body.z,
            supplied_right: motion.map_or(0.0, |motion| motion.achieved_body.z),
            reference,
            brush_x: pose.brush_x,
        })
    }
}

#[doc(hidden)]
pub struct Sample {
    pub prediction: Prediction,
    pub spawn: Vec3,
    pub right: f64,
    pub supplied_right: f64,
    pub reference: f64,
    pub brush_x: i16,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controller::SensorResolution;

    fn config() -> WorldConfig {
        WorldConfig { walk_speed: 120.0, ..WorldConfig::default() }
    }

    #[test]
    fn moving_hall_rejects_a_face_range_from_a_different_brush() {
        for split in [Split::Train, Split::HeldOut] {
            let hall = Hall::prepare(split, Motion::Moving, config()).unwrap();
            let mut scene = hall.scene().unwrap();
            assert!(scene.mark_translating_faces(0..6, split.brush().x_bounds).is_err());
        }
    }

    #[test]
    fn hall_cases_probe_visible_panels_with_full_lateral_motion() {
        let mut counts = Vec::new();
        for (split, faces) in [(Split::Train, 30), (Split::HeldOut, 12)] {
            for motion in [Motion::Static, Motion::Moving] {
                let hall = Hall::prepare(split, motion, config()).unwrap();
                assert_eq!(hall.scene().unwrap().surface_count(), faces);
                let mut previous: Option<i16> = None;
                let mut cases = std::collections::HashSet::new();
                for index in 0..hall.len() {
                    let (pose, probe) = hall.scenario(index);
                    if let Some(last) = previous {
                        assert!((pose.brush_x - last).abs() <= 4);
                    }
                    previous = Some(pose.brush_x);
                    assert!(cases.insert((pose.brush_x, probe.position.x.to_bits(),
                        probe.position.z.to_bits(), probe.intent == Intent::Right)));
                    let start = pose.arena.world().spawn(probe.position, 0.0).unwrap();
                    let moved = pose.arena.world().step(&start, probe.intent.action()).unwrap();
                    let achieved = moved.motion.achieved_body;
                    assert!((achieved.z.abs() - 4.0).abs() < 1e-6, "probe {index}, achieved {achieved:?}");
                    assert!(achieved.x.abs() < 0.10 && achieved.y.abs() < 0.10);
                    let label = pose.arena.evaluator().center_depth(&moved.next, 384.0).unwrap();
                    let DepthLabel::Surface { axial_map_units } = label else {
                        panic!("hall probe {index} misses panel");
                    };
                    let &(panel_x, _) = split.panels().iter()
                        .find(|(_, z)| (probe.position.z - *z).abs() <= 12.0).unwrap();
                    let shift = if panel_x == f64::from(split.brush().x_bounds[0]) {
                        f64::from(pose.brush_x)
                    } else {
                        0.0
                    };
                    let expected = panel_x + shift - probe.position.x;
                    assert!((axial_map_units - expected).abs() < 1e-6, "probe {index} read {axial_map_units}");
                }
                counts.push(hall.len());
            }
        }
        assert_eq!(counts, vec![216, 1080, 48, 240]);
    }

    #[test]
    fn moving_panel_changes_hull_1_occupancy_and_point_depth() {
        let hall = Hall::prepare(Split::HeldOut, Motion::Moving, config()).unwrap();
        let near = &hall.poses[0].arena;
        let far = &hall.poses[4].arena;
        let edge = Vec3::new(236.0, 24.03125, 0.0);
        assert!(matches!(near.world().spawn(edge, 0.0), Err(mantis_world::WorldError::OccupiedSpawn)));
        assert!(far.world().spawn(edge, 0.0).is_ok());
        let before_contact = Vec3::new(230.0, 24.03125, 0.0);
        let distance = |arena: &Arena| {
            let state = arena.world().spawn(before_contact, 0.0).unwrap();
            arena.world().step(&state, Intent::Forward.action()).unwrap().motion.achieved_body.x
        };
        assert!(distance(near) < 2.0);
        assert!((distance(far) - 4.0).abs() < 1e-6);
        let eye_base = Vec3::new(192.0, 24.03125, 0.0);
        for (arena, expected) in [(near, 56.0), (far, 72.0)] {
            let state = arena.world().spawn(eye_base, 0.0).unwrap();
            let DepthLabel::Surface { axial_map_units } =
                arena.evaluator().center_depth(&state, 384.0).unwrap()
            else {
                panic!("expected moving panel");
            };
            assert!((axial_map_units - expected).abs() < 1e-6);
        }
    }

    #[test]
    #[ignore = "requires a Vulkan adapter"]
    fn gpu_projects_the_moving_panel_from_one_camera() {
        let hall = Hall::prepare(Split::HeldOut, Motion::Moving, config()).unwrap();
        let sensor = SensorResolution::High;
        let settings = SensorSettings { focal_pixels: sensor.focal_pixels(), range: 384.0, background: 0 };
        let mut gpu = LifGpu::connect_for(&[0.0; mantis_lab::lif::WEIGHT_COUNT], sensor).unwrap();
        gpu.attach_raster(hall.scene().unwrap(), 384.0, 0, mantis_lab::raster::Shading::BakedLight, true).unwrap();
        let mut frames = Vec::new();
        for pose in [&hall.poses[0], &hall.poses[4]] {
            let state = pose.arena.world().spawn(Vec3::new(192.0, 24.03125, 0.0), 0.0).unwrap();
            let observer = pose.arena.observer(settings, |_| 0).unwrap();
            let mut frame = mantis_lab::GrayFrame::new(sensor.dimensions()).unwrap();
            gpu.capture_raster_with_brush_x(observer.camera(&state).unwrap(), &mut frame, f32::from(pose.brush_x))
                .unwrap();
            frames.push(frame);
        }
        assert_ne!(frames[0].pixels(), frames[1].pixels());
    }
}
