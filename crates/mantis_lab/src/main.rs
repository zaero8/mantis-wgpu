use mantis_cpu_renderer::Vec3 as RenderVec;
use mantis_lab::{default_results_dir, Arena, DepthLabel, GrayFrame, SensorSettings};
use mantis_world::{Action, Axis, Vec3, WorldConfig};
use std::{env, error::Error, fs, io::{BufWriter, Write}, path::Path};

const ROOM: &[u8] = include_bytes!("../fixtures/calibration_room.bsp");

fn save_frame(directory: &Path, name: &str, frame: &GrayFrame) -> std::io::Result<()> {
    let mut writer = BufWriter::new(fs::File::create(directory.join(format!("{name}.pgm")))?);
    frame.write_pgm(&mut writer)?;
    writer.flush()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    let output = match args.next() {
        Some(path) => path,
        None => default_results_dir()?.into_os_string(),
    };
    if args.next().is_some() {
        return Err("usage: mantis_lab [output-directory]".into());
    }
    let directory = Path::new(&output);
    let config = WorldConfig { walk_speed: 120.0, ..WorldConfig::default() };
    let arena = Arena::prepare(ROOM, config)?;
    let parent = arena.world().spawn(Vec3::new(0.0, 24.03125, 0.0), 0.0)?;
    let settings = SensorSettings { focal_pixels: 64.0, range: 256.0, background: 0 };
    let mut observer = arena.observer(settings, |RenderVec(_, y, z)| {
        let u = (z / 5.0).floor() as i64;
        let v = (y / 5.0).floor() as i64;
        if z.abs() < 0.25 {
            240
        } else {
            40 + ((u.wrapping_mul(53) ^ v.wrapping_mul(97)).rem_euclid(145) as u8)
        }
    })?;
    let mut evaluation = arena.evaluator();
    let mut frame = GrayFrame::new([65, 33])?;
    fs::create_dir_all(directory)?;
    observer.capture(&parent, &mut frame)?;
    save_frame(directory, "start", &frame)?;
    let mut journal = BufWriter::new(fs::File::create(directory.join("trial.csv"))?);
    writeln!(journal, "branch,tick,requested_right,achieved_right,axial_depth")?;

    for (name, action) in [
        ("left", Action::Move { forward: Axis::Neutral, strafe: Axis::Negative }),
        ("right", Action::Move { forward: Axis::Neutral, strafe: Axis::Positive }),
        ("wait", Action::Wait),
    ] {
        let transition = observer.advance(&parent, action, &mut frame)?;
        let label = evaluation.center_depth(&transition.next, settings.range)?;
        let depth = match label {
            DepthLabel::Surface { axial_map_units } => axial_map_units.to_string(),
            DepthLabel::Miss => String::new(),
        };
        save_frame(directory, name, &frame)?;
        writeln!(
            journal, "{name},{},{},{},{}",
            transition.next.tick(), transition.motion.requested_world.z,
            transition.motion.achieved_body.z, depth,
        )?;
    }
    journal.flush()?;
    println!("Wrote the starting view and three one-tick branches to {}", directory.display());
    Ok(())
}
