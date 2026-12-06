#![cfg(feature = "gpu-stub")]

use mantis_cpu_renderer::Vec3 as RenderVec;
use mantis_lab::{
    controller::{Intent, SensorFrame, SensorResolution},
    lif::{calibrate_for, calibrate_population, calibration_luminance, Population},
    lif_gpu::{DepthStatus, LifGpu},
    raster::{Scene, Shading},
    Arena, GrayFrame, SensorSettings,
};
use mantis_world::{Vec3, WorldConfig};

const ROOM: &[u8] = include_bytes!("../fixtures/calibration_room_raster.bsp");

#[test]
fn raster_fixture_adds_world_faces_to_the_point_and_clip_geometry() {
    let original = include_bytes!("../fixtures/calibration_room.bsp");
    fn lump(map: &[u8], index: usize) -> &[u8] {
        let at = 4 + 8 * index;
        let offset = i32::from_le_bytes(map[at..at + 4].try_into().unwrap()) as usize;
        let length = i32::from_le_bytes(map[at + 4..at + 8].try_into().unwrap()) as usize;
        &map[offset..offset + length]
    }
    for index in [1, 5, 9] {
        assert_eq!(lump(original, index), lump(ROOM, index));
    }
    assert_eq!(Scene::from_bsp29(ROOM, None).unwrap().surface_count(), 6);
    assert!(matches!(Scene::from_bsp29(original, None), Err(mantis_lab::raster::SceneError::EmptyWorld)));
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn raster_feeds_the_lif_pass_at_the_same_pose_as_the_cpu_reference() {
    let mode = SensorResolution::Compact;
    let config = WorldConfig { walk_speed: 120.0, ..WorldConfig::default() };
    let arena = Arena::prepare(ROOM, config).unwrap();
    let start = arena.world().spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0).unwrap();
    let next = arena.world().step(&start, Intent::Right.action()).unwrap();
    let settings = SensorSettings { focal_pixels: mode.focal_pixels(), range: 384.0, background: 0 };
    let mut observer = arena.observer(settings, |RenderVec(_, y, z)| {
        calibration_luminance(z as f32, (46.03125 - y) as f32, 203)
    }).unwrap();
    let mut rendered = GrayFrame::new(mode.dimensions()).unwrap();
    let mut expected = GrayFrame::new(mode.dimensions()).unwrap();
    let model = calibrate_for(mode);
    let mut gpu = LifGpu::connect_for(&model.weights, mode).unwrap();
    gpu.attach_raster(Scene::from_bsp29(ROOM, None).unwrap(), 384.0, 0, Shading::Calibration, true).unwrap();

    for state in [&start, &next.next] {
        gpu.capture_raster(observer.camera(state).unwrap(), &mut rendered).unwrap();
        observer.capture(state, &mut expected).unwrap();
        let max_error = rendered.pixels().iter().zip(expected.pixels())
            .map(|(a, b)| a.abs_diff(*b)).max().unwrap();
        assert!(max_error <= 1, "raster luminance error {max_error}");
    }

    let prime = gpu.exchange_raster(0, None, observer.camera(&start).unwrap()).unwrap();
    assert_eq!(prime.status, DepthStatus::Primed);
    assert_eq!(prime.packet.intent, Intent::Right);
    let raster = gpu.exchange_raster(1, Some(&next.motion), observer.camera(&next.next).unwrap()).unwrap();
    assert_eq!(raster.status, DepthStatus::Estimate);
    assert!(gpu.last_draws().triangles > 0);

    gpu.reset();
    observer.capture(&start, &mut expected).unwrap();
    gpu.exchange(SensorFrame { state_tick: 0, image: &expected, relative_motion: None }).unwrap();
    observer.capture(&next.next, &mut expected).unwrap();
    let cpu = gpu.exchange(SensorFrame {
        state_tick: 1, image: &expected, relative_motion: Some(&next.motion),
    }).unwrap();
    assert_eq!(raster.packet, cpu.packet);
    assert!((raster.depth.unwrap() - cpu.depth.unwrap()).abs() < 0.5);

    gpu.attach_raster(Scene::from_bsp29(ROOM, None).unwrap(), 384.0, 0, Shading::BakedLight, false).unwrap();
    gpu.capture_raster(observer.camera(&start).unwrap(), &mut rendered).unwrap();
    assert!(rendered.pixels().iter().max().unwrap() > rendered.pixels().iter().min().unwrap());
}

#[test]
#[ignore = "requires a Vulkan adapter"]
fn high_resolution_raster_drives_the_eight_channel_population() {
    let mode = SensorResolution::High;
    let population = Population::Tiles128;
    let config = WorldConfig { walk_speed: 120.0, ..WorldConfig::default() };
    let arena = Arena::prepare(ROOM, config).unwrap();
    let start = arena.world().spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0).unwrap();
    let step = arena.world().step(&start, Intent::Right.action()).unwrap();
    let settings = SensorSettings { focal_pixels: mode.focal_pixels(), range: 384.0, background: 0 };
    let observer = arena.observer(settings, |_| 0).unwrap();
    let model = calibrate_population(mode, population).unwrap();
    assert_eq!(model.weights.len(), 8193);
    let mut gpu = LifGpu::connect_population(&model.weights, mode, population).unwrap();
    gpu.attach_raster(Scene::from_bsp29(ROOM, None).unwrap(), 384.0, 0, Shading::Calibration, true).unwrap();
    let prime = gpu.exchange_raster(0, None, observer.camera(&start).unwrap()).unwrap();
    assert_eq!(prime.status, DepthStatus::Primed);
    let first = gpu.exchange_raster(1, Some(&step.motion), observer.camera(&step.next).unwrap()).unwrap();
    assert_eq!(first.status, DepthStatus::Estimate);
    assert!(gpu.last_draws().triangles > 0);
    assert!(gpu.apply_feedback(1, 64.0).unwrap());
}
