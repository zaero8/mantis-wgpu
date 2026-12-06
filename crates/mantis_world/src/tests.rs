use super::*;

const FLAT: &[u8] = include_bytes!("../fixtures/c01_flat.bsp");
const WALL: &[u8] = include_bytes!("../fixtures/c02_wall_slide.bsp");
const STEP: &[u8] = include_bytes!("../fixtures/c03_step.bsp");
const LEDGE: &[u8] = include_bytes!("../fixtures/c04_ledge.bsp");
const SLOPE: &[u8] = include_bytes!("../fixtures/c05_slope.bsp");

fn positions_near(actual: Vec3, expected: Vec3, tolerance: f64) -> bool {
    [(actual.x, expected.x), (actual.y, expected.y), (actual.z, expected.z)]
        .into_iter()
        .all(|(a, b)| (a - b).abs() <= tolerance)
}

fn numbers(line: &str) -> Vec<f64> {
    line.split(',').map(|value| value.parse().unwrap()).collect()
}

fn replay(bytes: &[u8], inputs_and_reference: &str, count: usize) {
    let scene = PreparedScene::from_bsp(bytes).unwrap();
    let world = scene.instantiate(WorldConfig::default()).unwrap();
    let mut lines = inputs_and_reference.lines();
    let spawn = numbers(lines.next().unwrap());
    let mut body = world.spawn(Vec3::new(spawn[0], spawn[1], spawn[2]), 0.0).unwrap().body();
    assert_eq!(body.grounding, Grounding::Grounded);
    assert_eq!(lines.clone().count(), count);

    // The historical fixtures supply exact world-space displacement. They
    // exercise the static solver behind World::step without widening its API.
    for (index, line) in lines.enumerate() {
        let data = numbers(line);
        let delta = Vec3::new(data[0], 0.0, data[1]);
        let position = Vec3::new(data[2], data[3], data[4]);
        let velocity = Vec3::new(data[5], data[6], data[7]);
        let grounding = if data[8] == 1.0 { Grounding::Grounded } else { Grounding::Airborne };
        let solved = movement::advance(world.hull(), body, delta, 0.0, data[9] == 1.0, &world.config).unwrap();
        body = solved.body;
        assert_eq!(solved.resolution, Resolution::Completed, "tick {}", index + 1);
        assert!(positions_near(body.position, position, 1e-5), "tick {}: {body:?} vs {position:?}", index + 1);
        assert!(positions_near(body.velocity, velocity, 1e-6), "tick {}: {body:?} vs {velocity:?}", index + 1);
        assert_eq!(body.grounding, grounding, "tick {}", index + 1);
    }
}

#[test]
fn matches_retained_static_movement_replays() {
    replay(FLAT, include_str!("../fixtures/c01_flat_walk.csv"), 300);
    replay(WALL, include_str!("../fixtures/c02_oblique_wall_slide.csv"), 120);
    replay(STEP, include_str!("../fixtures/c03_step_ascent_descent.csv"), 40);
    replay(LEDGE, include_str!("../fixtures/c04_ledge_walkoff.csv"), 100);
    replay(SLOPE, include_str!("../fixtures/c05_jump_slope_landing.csv"), 90);
}

#[test]
fn typed_actions_branch_from_the_same_state_and_reject_other_worlds() {
    let scene = PreparedScene::from_bsp(FLAT).unwrap();
    let world = scene.instantiate(WorldConfig::default()).unwrap();
    let other_world = scene.instantiate(WorldConfig::default()).unwrap();
    let root = world.spawn(Vec3::new(0.0, 0.03125, 0.0), 0.0).unwrap();
    let go_right = Action::Move { forward: Axis::Neutral, strafe: Axis::Positive };
    let right = world.step(&root, go_right).unwrap();
    let wait = world.step(&root, Action::Wait).unwrap();
    let again = world.step(&root, go_right).unwrap();
    assert_eq!(root.tick(), 0);
    assert_eq!(right.next.tick(), 1);
    assert_eq!(wait.next.body(), root.body());
    assert_eq!(again.next.body(), right.next.body());
    assert_eq!(again.motion, right.motion);
    assert!((right.motion.achieved_body.z - 2.56).abs() < 1e-12);
    assert!(matches!(other_world.step(&root, go_right), Err(WorldError::ForeignSnapshot)));
    assert!(matches!(other_world.eye_pose(&root), Err(WorldError::ForeignSnapshot)));

    let turn = world.step(&root, Action::Turn(Side::Left)).unwrap();
    assert!(turn.next.body().yaw > 0.0);
    assert_eq!(turn.motion.achieved_world, Vec3::ZERO);
    let forward = world.eye_pose(&turn.next).unwrap().forward;
    assert!(forward.x > 0.0 && forward.z < 0.0);
}

#[test]
fn checked_spawn_and_jump_admission() {
    let scene = PreparedScene::from_bsp(FLAT).unwrap();
    let world = scene.instantiate(WorldConfig::default()).unwrap();
    assert!(matches!(world.spawn(Vec3::new(0.0, -1.0, 0.0), 0.0), Err(WorldError::OccupiedSpawn)));
    assert!(matches!(world.spawn(Vec3::ZERO, f64::NAN), Err(WorldError::InvalidSpawn)));
    let start = world.spawn(Vec3::new(0.0, 0.03125, 0.0), 0.0).unwrap();
    let action = Action::Jump { forward: Axis::Neutral, strafe: Axis::Neutral };
    let first = world.step(&start, action).unwrap();
    assert_eq!(first.motion.jump, JumpOutcome::Started);
    assert_eq!(first.next.body().grounding, Grounding::Airborne);
    let second = world.step(&first.next, action).unwrap();
    assert_eq!(second.motion.jump, JumpOutcome::DeniedAirborne);
    assert!(second.next.body().velocity.y < first.next.body().velocity.y);
    let airborne = world.spawn(Vec3::new(0.0, 5.0, 0.0), 0.0).unwrap();
    let mut body = airborne;
    for _ in 0..30 {
        body = world.step(&body, Action::Wait).unwrap().next;
    }
    assert_eq!(body.body().grounding, Grounding::Grounded);
    assert!((body.body().position.y - 0.03125).abs() < 1e-8);
}

#[test]
fn malformed_compiled_hull_is_rejected_before_spawn() {
    assert!(matches!(PreparedScene::from_bsp(&FLAT[..100]), Err(BspError::Header)));
    let at = 4 + 9 * 8;
    let clip = i32::from_le_bytes(FLAT[at..at + 4].try_into().unwrap()) as usize;
    let mut cyclic = FLAT.to_vec();
    cyclic[clip + 4..clip + 6].copy_from_slice(&0_i16.to_le_bytes());
    assert!(matches!(PreparedScene::from_bsp(cyclic), Err(BspError::Cycle)));
    let mut invalid = FLAT.to_vec();
    invalid[clip..clip + 4].copy_from_slice(&32767_i32.to_le_bytes());
    assert!(matches!(PreparedScene::from_bsp(invalid), Err(BspError::PlaneReference)));
}
