use mantis_cpu_renderer::{Camera, SensorRenderer, Vec3 as RenderVec};
use mantis_lab::{Arena, DepthLabel, GrayFrame, LabError, SensorSettings};
use mantis_world::{Action, Axis, Grounding, Vec3, WorldConfig, WorldError};
use std::io;

const BSP: &[u8] = include_bytes!("../fixtures/calibration_room.bsp");
const SETTINGS: SensorSettings = SensorSettings { focal_pixels: 64.0, range: 256.0, background: 0 };
const STRAFE_RIGHT: Action = Action::Move { forward: Axis::Neutral, strafe: Axis::Positive };

fn arena() -> Arena {
    let config = WorldConfig { walk_speed: 120.0, ..WorldConfig::default() };
    Arena::prepare(BSP, config).unwrap()
}

fn thin_marker(p: RenderVec) -> u8 {
    if p.2.abs() < 0.25 { 255 } else { 0 }
}

fn marker_column(frame: &GrayFrame) -> usize {
    let width = frame.width() as usize;
    let row = frame.height() as usize / 2;
    let columns: Vec<_> = frame.pixels()[row * width..(row + 1) * width]
        .iter()
        .enumerate()
        .filter_map(|(col, &pixel)| (pixel == 255).then_some(col))
        .collect();
    assert_eq!(columns.len(), 1);
    columns[0]
}

#[test]
fn sensor_uses_resolved_eye_pose_and_evaluator_keeps_a_separate_depth() {
    let arena = arena();
    let parent = arena.world().spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0).unwrap();
    let mut observer = arena.observer(SETTINGS, thin_marker).unwrap();
    let mut evaluator = arena.evaluator();
    let mut frame = GrayFrame::new([65, 33]).unwrap();

    observer.capture(&parent, &mut frame).unwrap();
    assert_eq!(marker_column(&frame), 32);
    let right = observer.advance(&parent, STRAFE_RIGHT, &mut frame).unwrap();
    assert_eq!(right.motion.achieved_body.z, 4.0);
    assert_eq!(right.next.tick(), 1);
    assert_eq!(marker_column(&frame), 28);
    let expected = DepthLabel::Surface { axial_map_units: 64.0 };
    assert_eq!(evaluator.center_depth(&parent, 256.0).unwrap(), expected);
    assert_eq!(evaluator.center_depth(&right.next, 256.0).unwrap(), expected);
    assert_eq!(evaluator.center_depth(&right.next, 32.0).unwrap(), DepthLabel::Miss);

    let wait = observer.advance(&parent, Action::Wait, &mut frame).unwrap();
    assert_eq!(wait.next.tick(), 1);
    assert_eq!(marker_column(&frame), 32);
    assert_eq!(parent.tick(), 0);
}

#[test]
fn compiled_body_wall_limits_motion_before_the_point_wall() {
    let arena = arena();
    let position = Vec3::new(0.0, 24.03125, 31.0);
    let parent = arena.world().spawn(position, 0.0).unwrap();
    let mut observer = arena.observer(SETTINGS, thin_marker).unwrap();
    let mut frame = GrayFrame::new([65, 33]).unwrap();
    let result = observer.advance(&parent, STRAFE_RIGHT, &mut frame).unwrap();

    assert_eq!(result.motion.requested_world.z, 4.0);
    assert!((result.motion.achieved_body.z - 0.96875).abs() < 1e-10);
    assert_eq!(result.motion.contacts.wall, Some(Vec3::new(0.0, 0.0, -1.0)));
    assert_eq!(result.next.body().grounding, Grounding::Grounded);
    assert_eq!(parent.body().position, position);
}

#[test]
fn replacement_renderer_failure_preserves_parent_and_previous_frame() {
    struct Replacement { fail_next: bool }

    impl SensorRenderer for Replacement {
        type Error = io::Error;

        fn render_into(&mut self, _camera: Camera, frame: &mut GrayFrame) -> io::Result<()> {
            if std::mem::take(&mut self.fail_next) {
                return Err(io::Error::new(io::ErrorKind::Other, "injected capture failure"));
            }
            frame.pixels_mut().fill(42);
            Ok(())
        }
    }

    let arena = arena();
    let parent = arena.world().spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0).unwrap();
    let mut observer = arena.with_renderer(64.0, Replacement { fail_next: true }).unwrap();
    let mut frame = GrayFrame::new([2, 1]).unwrap();
    frame.pixels_mut().fill(17);
    let failed = observer.advance(&parent, STRAFE_RIGHT, &mut frame);
    assert!(matches!(failed, Err(LabError::Capture(_))));
    assert_eq!(frame.pixels(), &[17, 17]);
    assert_eq!(parent.tick(), 0);
    assert_eq!(observer.advance(&parent, STRAFE_RIGHT, &mut frame).unwrap().next.tick(), 1);
    assert_eq!(frame.pixels(), &[42, 42]);

    let other_arena = Arena::prepare(BSP, WorldConfig::default()).unwrap();
    let foreign = other_arena.world().spawn(parent.body().position, 0.0).unwrap();
    assert!(matches!(observer.capture(&foreign, &mut frame), Err(LabError::World(WorldError::ForeignSnapshot))));
}

#[test]
fn corridor_loads_authored_spawn_and_separates_eye_and_body_queries() {
    let bytes = include_bytes!("../fixtures/training_corridor.bsp").as_slice();
    let arena = Arena::prepare(bytes, WorldConfig::default()).unwrap();
    let spawn = arena.map_info().player_start.unwrap();
    assert_eq!(spawn.position, Vec3::new(0.0, 24.03125, 0.0));
    assert_eq!(spawn.yaw, 0.0);
    assert_eq!(arena.map_info().inline_models, 0);
    let mut state = arena.world().spawn(spawn.position, spawn.yaw).unwrap();
    let mut evaluator = arena.evaluator();
    let mut observer = arena.observer(SETTINGS, |_| 180).unwrap();
    let mut frame = GrayFrame::new([65, 33]).unwrap();
    assert_eq!(evaluator.center_depth(&state, 256.0).unwrap(), DepthLabel::Surface { axial_map_units: 80.0 });
    observer.capture(&state, &mut frame).unwrap();
    assert_eq!(frame.pixels()[16 * 65 + 32], 180);
    let forward = Action::Move { forward: Axis::Positive, strafe: Axis::Neutral };
    for _ in 0..40 {
        state = observer.advance(&state, forward, &mut frame).unwrap().next;
    }
    assert!((state.body().position.x - 63.96875).abs() < 1e-8);
    let DepthLabel::Surface { axial_map_units } = evaluator.center_depth(&state, 256.0).unwrap() else {
        panic!("forward point ray should still hit the silhouette");
    };
    assert!((axial_map_units - 16.03125).abs() < 1e-8);
}

#[test]
fn inline_models_can_only_be_omitted_by_explicit_policy() {
    use mantis_world::{BspError, InlinePolicy};

    let mut bytes = BSP.to_vec();
    let models_entry = 4 + 14 * 8;
    let offset = i32::from_le_bytes(bytes[models_entry..models_entry + 4].try_into().unwrap()) as usize;
    let second_model = bytes[offset..offset + 64].to_vec();
    assert_eq!(offset + 64, bytes.len());
    bytes.extend_from_slice(&second_model);
    bytes[models_entry + 4..models_entry + 8].copy_from_slice(&128_i32.to_le_bytes());
    assert!(matches!(
        Arena::prepare(bytes.clone(), WorldConfig::default()),
        Err(LabError::PhysicalPreparation(BspError::InlineModels(1)))
    ));
    let arena = Arena::prepare_with_policy(bytes, WorldConfig::default(), InlinePolicy::WorldOnly).unwrap();
    assert_eq!(arena.map_info().inline_models, 1);
}
