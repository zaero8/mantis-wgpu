#![cfg(feature = "gpu-stub")]

use mantis_lab::{
    controller::{Intent, SensorFrame, FRAME_HEIGHT, FRAME_WIDTH},
    lif::{planar_pair, LifReference, LEARNING_RATE, NEURONS, REFERENCE_DEPTH, WEIGHT_COUNT},
    lif_gpu::{DepthStatus, LifGpu},
    Arena, GrayFrame,
};
use mantis_world::{Vec3, WorldConfig};

#[test]
#[ignore = "requires a Vulkan adapter"]
fn lif_vulkan_matches_the_cpu_readout_and_applies_tick_bound_feedback() {
    let room = include_bytes!("../fixtures/calibration_room.bsp").as_slice();
    let config = WorldConfig { walk_speed: 120.0, ..WorldConfig::default() };
    let arena = Arena::prepare(room, config).unwrap();
    let world = arena.world();
    let start = world.spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0).unwrap();
    let transition = world.step(&start, Intent::Right.action()).unwrap();
    let right = transition.motion.achieved_body.z as f32;
    assert_eq!(right, 4.0);
    let (before, after) = planar_pair(64.0, right, 5);
    let mut frame = GrayFrame::new([FRAME_WIDTH, FRAME_HEIGHT]).unwrap();

    let mut weights = [0.015; WEIGHT_COUNT];
    weights[NEURONS] = 0.5;
    let cpu = LifReference::default().observe(&before, &after, Some(right), &weights);
    assert!(cpu.fresh_spikes > 0);
    let mut gpu = LifGpu::connect(&weights).unwrap();
    let mut test_probe = |backend: &mut LifGpu| {
        frame.pixels_mut().copy_from_slice(&before);
        let prime = backend.exchange(SensorFrame { state_tick: 0, image: &frame, relative_motion: None }).unwrap();
        assert_eq!(prime.status, DepthStatus::Primed);
        assert_eq!(prime.packet.intent, Intent::Right);

        let parent = backend.checkpoint().unwrap();
        frame.pixels_mut().copy_from_slice(&after);
        let result = backend.exchange(SensorFrame {
            state_tick: 1, image: &frame, relative_motion: Some(&transition.motion),
        }).unwrap();
        assert_eq!(result.status, DepthStatus::Estimate);
        assert_eq!(result.packet.from_tick, 1);
        backend.restore(&parent).unwrap();
        let again = backend.exchange(SensorFrame {
            state_tick: 1, image: &frame, relative_motion: Some(&transition.motion),
        }).unwrap();
        assert_eq!(result, again);
        (REFERENCE_DEPTH / result.depth.unwrap(), parent)
    };
    let (first, parent) = test_probe(&mut gpu);
    assert!((first - cpu.raw_inverse_depth).abs() < 2e-5);
    assert!(gpu.apply_feedback(0, 64.0).is_err());
    assert!(gpu.apply_feedback(1, 64.0).unwrap());
    assert!(!gpu.apply_feedback(1, 64.0).unwrap());
    assert!(gpu.restore(&parent).is_err());
    gpu.reset();
    let (updated, _) = test_probe(&mut gpu);
    let expected = first + LEARNING_RATE * (1.0 - first);
    assert!((updated - expected).abs() < 2e-5);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn high_resolution_vulkan_agrees_with_the_sampled_cpu_reference() {
    use mantis_lab::{controller::SensorResolution, lif::planar_pair_for};
    let resolution = SensorResolution::High;
    let room = include_bytes!("../fixtures/calibration_room.bsp").as_slice();
    let config = WorldConfig { walk_speed: 120.0, ..WorldConfig::default() };
    let arena = Arena::prepare(room, config).unwrap();
    let world = arena.world();
    let start = world.spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0).unwrap();
    let transition = world.step(&start, Intent::Right.action()).unwrap();
    let right = transition.motion.achieved_body.z as f32;
    let (before, after) = planar_pair_for(resolution, 64.0, right, 5);
    let mut frame = GrayFrame::new(resolution.dimensions()).unwrap();
    let mut weights = [0.015; WEIGHT_COUNT];
    weights[NEURONS] = 0.5;
    let cpu = LifReference::default().observe_frame(
        &before, &after, Some(right), &weights, resolution,
    ).unwrap();
    assert!(cpu.fresh_spikes > 0);
    let mut gpu = LifGpu::connect_for(&weights, resolution).unwrap();
    frame.pixels_mut().copy_from_slice(&before);
    let prime = gpu.exchange(SensorFrame { state_tick: 0, image: &frame, relative_motion: None }).unwrap();
    assert_eq!(prime.packet.intent, Intent::Right);
    frame.pixels_mut().copy_from_slice(&after);
    let result = gpu.exchange(SensorFrame {
        state_tick: 1, image: &frame, relative_motion: Some(&transition.motion),
    }).unwrap();
    assert_eq!(result.status, DepthStatus::Estimate);
    assert!((REFERENCE_DEPTH / result.depth.unwrap() - cpu.raw_inverse_depth).abs() < 2e-5);
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn wide_population_reduces_traces_and_learns_across_workgroups() {
    use mantis_lab::{controller::SensorResolution, lif::{planar_pair_for, Population}};
    let resolution = SensorResolution::High;
    let population = Population::Wide;
    let arena = Arena::prepare(
        include_bytes!("../fixtures/calibration_room.bsp").as_slice(),
        WorldConfig { walk_speed: 120.0, ..WorldConfig::default() },
    ).unwrap();
    let world = arena.world();
    let start = world.spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0).unwrap();
    let transition = world.step(&start, Intent::Right.action()).unwrap();
    let (before, after) = planar_pair_for(resolution, 64.0, 4.0, 5);
    let mut frame = GrayFrame::new(resolution.dimensions()).unwrap();
    let mut weights = vec![0.000_1; population.neurons() + 1];
    weights[population.neurons()] = 0.5;
    let mut gpu = LifGpu::connect_population(&weights, resolution, population).unwrap();
    let mut probe = |gpu: &mut LifGpu| {
        frame.pixels_mut().copy_from_slice(&before);
        let prime = gpu.exchange(SensorFrame { state_tick: 0, image: &frame, relative_motion: None }).unwrap();
        assert_eq!(prime.status, DepthStatus::Primed);
        let checkpoint = gpu.checkpoint().unwrap();
        frame.pixels_mut().copy_from_slice(&after);
        let sensor = || SensorFrame { state_tick: 1, image: &frame, relative_motion: Some(&transition.motion) };
        let estimate = gpu.exchange(sensor()).unwrap();
        assert_eq!(estimate.status, DepthStatus::Estimate);
        gpu.restore(&checkpoint).unwrap();
        assert_eq!(gpu.exchange(sensor()).unwrap(), estimate);
        REFERENCE_DEPTH / estimate.depth.unwrap()
    };
    let first = probe(&mut gpu);
    assert!(first > 0.55);
    assert!(gpu.apply_feedback(1, 64.0).unwrap());
    gpu.reset();
    let updated = probe(&mut gpu);
    assert!((updated - (first + LEARNING_RATE * (1.0 - first))).abs() < 2e-5);
}
