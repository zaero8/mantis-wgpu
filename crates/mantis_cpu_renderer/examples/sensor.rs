use mantis_cpu_renderer::{bsp::BspWorld, Camera, CpuRenderer, GrayFrame, SensorRenderer, Vec3};
use std::{env, error::Error, fs, io::{self, Write}, path::PathBuf};

const FIXTURE: &[u8] = include_bytes!("../fixtures/wall-visual-fixture.bsp");

fn luminance(point: Vec3) -> u8 {
    let column = (point.0 / 6.0).floor() as i64;
    let row = (point.1 / 6.0).floor() as i64;
    let noise = (column.wrapping_mul(53) ^ row.wrapping_mul(97)).rem_euclid(143) as u8;
    55 + noise
}

fn main() -> Result<(), Box<dyn Error>> {
    let directory: PathBuf = env::args_os()
        .nth(1)
        .map_or_else(|| PathBuf::from("frames"), PathBuf::from);
    fs::create_dir_all(&directory)?;

    let scene = BspWorld::from_bytes(FIXTURE)?;
    let mut renderer = CpuRenderer::new(scene.raycaster(), luminance, 128.0, 0)?;
    let mut frame = GrayFrame::new([65, 33])?;
    let forward = Vec3(0.0, 0.0, -1.0);
    let up = Vec3(0.0, 1.0, 0.0);
    let start = Camera::new(Vec3(0.0, 0.0, 0.0), forward, up, 64.0)?;
    let moved = Camera::new(Vec3(4.0, 0.0, 0.0), forward, up, 64.0)?;
    let [left, right] = start.stereo_pair(4.0)?;
    for (name, camera) in [
        ("mono-before.pgm", start),
        ("mono-after.pgm", moved),
        ("stereo-left.pgm", left),
        ("stereo-right.pgm", right),
    ] {
        renderer.render_into(camera, &mut frame)?;
        let mut file = io::BufWriter::new(fs::File::create(directory.join(name))?);
        frame.write_pgm(&mut file)?;
        file.flush()?;
    }
    Ok(())
}
