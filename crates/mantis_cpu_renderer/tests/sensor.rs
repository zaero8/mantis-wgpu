use mantis_cpu_renderer::{bsp::{BspError, BspWorld}, render, Camera, Ray, Raycaster, Vec3};

const FIXTURE: &[u8] = include_bytes!("../fixtures/wall-visual-fixture.bsp");
const FORWARD: Vec3 = Vec3(0.0, 0.0, -1.0);
const UP: Vec3 = Vec3(0.0, 1.0, 0.0);
const ORIGIN: Vec3 = Vec3(0.0, 0.0, 0.0);

fn fixture_offset(index: usize) -> usize {
    let at = 4 + index * 8;
    i32::from_le_bytes(FIXTURE[at..at + 4].try_into().unwrap()) as usize
}

#[test]
fn point_trace_checks_first_contact_from_which_luminance_is_sampled() {
    let world = BspWorld::from_bytes(FIXTURE).unwrap();
    let mut rays = world.raycaster();
    let ray = Ray::new(ORIGIN, FORWARD, 128.0).unwrap();
    assert_eq!(rays.first_hit(ray).unwrap(), Some(64.0));
    let ray = Ray::new(ORIGIN, FORWARD, 64.0).unwrap();
    assert_eq!(rays.first_hit(ray).unwrap(), Some(64.0));
    let ray = Ray::new(ORIGIN, FORWARD, 63.0).unwrap();
    assert_eq!(rays.first_hit(ray).unwrap(), None);
    let ray = Ray::new(Vec3(0.0, 0.0, -65.0), Vec3(0.0, 0.0, 1.0), 128.0).unwrap();
    assert_eq!(rays.first_hit(ray).unwrap(), Some(0.0));

    let camera = Camera::new(ORIGIN, FORWARD, UP, 64.0).unwrap();
    let frame = render(camera, &mut rays, [1, 1], 128.0, 7, |p| {
        if p == Vec3(0.0, 0.0, -64.0) { 220 } else { 0 }
    }).unwrap();
    assert_eq!(frame.pixels(), &[220]);
    let mut pgm = Vec::new();
    frame.write_pgm(&mut pgm).unwrap();
    assert_eq!(pgm.as_slice(), b"P5\n1 1\n255\n\xdc");

    let frame = render(camera, &mut rays, [1, 1], 63.0, 7, |_| panic!("miss has no surface")).unwrap();
    assert_eq!(frame.pixels(), &[7]);
}

#[test]
fn translated_and_stereo_views_shift_a_world_anchored_feature() {
    let world = BspWorld::from_bytes(FIXTURE).unwrap();
    let mut rays = world.raycaster();
    let start = Camera::new(ORIGIN, FORWARD, UP, 64.0).unwrap();
    let moved = Camera::new(Vec3(4.0, 0.0, 0.0), FORWARD, UP, 64.0).unwrap();
    let [left, right] = start.stereo_pair(4.0).unwrap();
    let mut feature_column = |camera| {
        let image = render(camera, &mut rays, [33, 1], 128.0, 0, |p| {
            if p.0.abs() < 0.25 { 255 } else { 0 }
        }).unwrap();
        let positions: Vec<_> = image.pixels().iter().enumerate()
            .filter_map(|(column, &value)| (value == 255).then_some(column))
            .collect();
        assert_eq!(positions.len(), 1);
        positions[0]
    };
    // f * baseline / depth = 64 * 4 / 64 = 4 pixels.
    assert_eq!(feature_column(start), 16);
    assert_eq!(feature_column(moved), 12);
    assert_eq!(feature_column(left), 18);
    assert_eq!(feature_column(right), 14);
}

#[test]
fn malformed_geometry_is_rejected_before_use() {
    assert!(matches!(BspWorld::from_bytes(&FIXTURE[..100]), Err(BspError::Header)));
    let node = fixture_offset(5);
    let mut cyclic = FIXTURE.to_vec();
    cyclic[node + 4..node + 6].copy_from_slice(&0_i16.to_le_bytes());
    assert!(matches!(BspWorld::from_bytes(&cyclic), Err(BspError::Cycle)));

    let mut bad_reference = FIXTURE.to_vec();
    bad_reference[node + 4..node + 6].copy_from_slice(&(-3_i16).to_le_bytes());
    assert!(matches!(BspWorld::from_bytes(&bad_reference), Err(BspError::Reference)));

    let mut nonfinite = FIXTURE.to_vec();
    let plane = fixture_offset(1);
    nonfinite[plane + 12..plane + 16].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(matches!(BspWorld::from_bytes(&nonfinite), Err(BspError::Plane)));
}

#[test]
fn nearer_solid_occludes_a_second_wall() {
    fn replace_lump(bytes: &mut Vec<u8>, index: usize, payload: &[u8]) {
        let at = 4 + index * 8;
        let offset = bytes.len() as i32;
        bytes[at..at + 4].copy_from_slice(&offset.to_le_bytes());
        bytes[at + 4..at + 8].copy_from_slice(&(payload.len() as i32).to_le_bytes());
        bytes.extend_from_slice(payload);
    }

    let mut map = FIXTURE.to_vec();
    let plane = fixture_offset(1);
    let node = fixture_offset(5);
    let mut planes = Vec::new();
    let mut nodes = Vec::new();
    for (index, (depth, front, back)) in [
        (40.0_f32, 1_i16, -2_i16),
        (50.0, 2, -1),
        (64.0, -1, -2),
    ].into_iter().enumerate() {
        let mut plane_record = FIXTURE[plane..plane + 20].to_vec();
        plane_record[12..16].copy_from_slice(&depth.to_le_bytes());
        planes.extend(plane_record);

        let mut node_record = FIXTURE[node..node + 24].to_vec();
        node_record[0..4].copy_from_slice(&(index as i32).to_le_bytes());
        node_record[4..6].copy_from_slice(&front.to_le_bytes());
        node_record[6..8].copy_from_slice(&back.to_le_bytes());
        nodes.extend(node_record);
    }
    replace_lump(&mut map, 1, &planes);
    replace_lump(&mut map, 5, &nodes);

    let world = BspWorld::from_bytes(&map).unwrap();
    let mut rays = world.raycaster();
    let start = Ray::new(ORIGIN, FORWARD, 128.0).unwrap();
    let between_walls = Ray::new(Vec3(0.0, 0.0, -55.0), FORWARD, 128.0).unwrap();
    assert_eq!(rays.first_hit(start).unwrap(), Some(40.0));
    let farther = rays.first_hit(between_walls).unwrap().unwrap();
    assert!((farther - 9.0).abs() < 1e-12);
}

#[test]
fn engine_capture_preserves_previous_frame_if_a_query_fails() {
    use mantis_cpu_renderer::{CpuRenderer, GrayFrame, RenderError, SensorRenderer};
    use std::cell::Cell;

    struct FaultOnce(usize);

    impl Raycaster for FaultOnce {
        type Error = &'static str;

        fn first_hit(&mut self, _ray: Ray) -> Result<Option<f64>, Self::Error> {
            self.0 += 1;
            if self.0 == 4 {
                return Err("query failure");
            }
            Ok(Some(1.0))
        }
    }

    fn capture<R: SensorRenderer>(
        backend: &mut R,
        camera: Camera,
        frame: &mut GrayFrame,
    ) -> Result<(), R::Error> {
        backend.render_into(camera, frame)
    }

    assert!(GrayFrame::new([0, 1]).is_err());
    let camera = Camera::new(ORIGIN, FORWARD, UP, 64.0).unwrap();
    let mut frame = GrayFrame::new([2, 1]).unwrap();
    let luminance = Cell::new(20);
    let mut renderer = CpuRenderer::new(FaultOnce(0), |_| luminance.get(), 128.0, 0).unwrap();

    capture(&mut renderer, camera, &mut frame).unwrap();
    assert_eq!(frame.pixels(), &[20, 20]);
    luminance.set(230);
    let failure = capture(&mut renderer, camera, &mut frame);
    assert_eq!(failure, Err(RenderError::Query("query failure")));
    assert_eq!(frame.pixels(), &[20, 20]);
    capture(&mut renderer, camera, &mut frame).unwrap();
    assert_eq!(frame.pixels(), &[230, 230]);
}
