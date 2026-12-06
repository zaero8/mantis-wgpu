use mantis_cpu_renderer::Vec3 as RenderVec;
use mantis_lab::{
    controller::{SensorFrame, FRAME_HEIGHT, FRAME_WIDTH},
    gpu::GpuStub,
    Arena, DepthLabel, GrayFrame, SensorSettings,
};
use mantis_world::{InlinePolicy, MapSpawn, Vec3, WorldConfig};
use std::{
    env,
    error::Error,
    ffi::OsString,
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

const CORRIDOR: &[u8] = include_bytes!("../../fixtures/training_corridor.bsp");
const MAX_MAP_BYTES: u64 = 64 * 1024 * 1024;
const USAGE: &str =
    "mantis_pipeline [--map PATH] [--world-only] [--spawn X Y Z YAW_DEG] [--ticks N] [--out DIR]";

struct Options {
    map: Option<PathBuf>,
    inline: InlinePolicy,
    spawn: Option<MapSpawn>,
    ticks: u32,
    out: PathBuf,
}

fn parse_args() -> Result<Option<Options>, Box<dyn Error>> {
    let mut options = Options {
        map: None, inline: InlinePolicy::Reject, spawn: None, ticks: 48, out: "frames".into(),
    };
    let mut args = env::args_os().skip(1);
    let value = |args: &mut dyn Iterator<Item = OsString>| {
        args.next().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "missing option value"))
    };
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--help" | "-h") => return Ok(None),
            Some("--map") => options.map = Some(value(&mut args)?.into()),
            Some("--world-only") => options.inline = InlinePolicy::WorldOnly,
            Some("--ticks") => {
                options.ticks = value(&mut args)?.to_string_lossy().parse()?;
                if options.ticks == 0 {
                    return Err("--ticks must be positive".into());
                }
            }
            Some("--out") => options.out = value(&mut args)?.into(),
            Some("--spawn") => {
                let mut coordinates = [0.0_f64; 4];
                for coordinate in &mut coordinates {
                    *coordinate = value(&mut args)?.to_string_lossy().parse()?;
                }
                let [x, y, z, degrees] = coordinates;
                options.spawn = Some(MapSpawn { position: Vec3::new(x, y, z), yaw: degrees.to_radians() });
            }
            _ => return Err(format!("unknown option {:?}\n{USAGE}", arg).into()),
        }
    }
    Ok(Some(options))
}

fn read_map(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(MAX_MAP_BYTES + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 > MAX_MAP_BYTES {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "BSP exceeds the 64 MiB admission limit"));
    }
    Ok(bytes)
}

fn procedural_luminance(RenderVec(x, y, z): RenderVec) -> u8 {
    let a = (x / 7.0).floor() as i64;
    let b = (y / 7.0).floor() as i64;
    let c = (z / 7.0).floor() as i64;
    let value = a.wrapping_mul(73) ^ b.wrapping_mul(53) ^ c.wrapping_mul(97);
    55 + value.rem_euclid(145) as u8
}

fn save_frame(path: &Path, frame: &GrayFrame) -> io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);
    frame.write_pgm(&mut file)?;
    file.flush()
}

fn main() -> Result<(), Box<dyn Error>> {
    let Some(options) = parse_args()? else {
        println!("{USAGE}");
        return Ok(());
    };
    let config = WorldConfig::default();
    let arena = match &options.map {
        Some(path) => Arena::prepare_with_policy(read_map(path)?, config, options.inline)?,
        None => Arena::prepare_with_policy(CORRIDOR, config, options.inline)?,
    };
    let info = arena.map_info();
    if info.inline_models != 0 {
        eprintln!("World-only mode omits {} inline BSP models.", info.inline_models);
    }
    let spawn = options.spawn.or(info.player_start)
        .ok_or("BSP has no usable info_player_start; supply --spawn in EVO Y-up coordinates")?;
    let mut state = arena.world().spawn(spawn.position, spawn.yaw)?;
    let settings = SensorSettings { focal_pixels: 64.0, range: 384.0, background: 0 };
    let mut observer = arena.observer(settings, procedural_luminance)?;
    let mut evaluator = arena.evaluator();
    let mut frame = GrayFrame::new([FRAME_WIDTH, FRAME_HEIGHT])?;
    observer.capture(&state, &mut frame)?;

    let mut controller = GpuStub::connect()?;
    let adapter = controller.adapter_info();
    println!("wgpu adapter: {} ({:?}, {:?})", adapter.name, adapter.backend, adapter.device_type);

    fs::create_dir_all(&options.out)?;
    save_frame(&options.out.join("start.pgm"), &frame)?;
    let mut journal = BufWriter::new(File::create(options.out.join("trial.csv"))?);
    writeln!(journal, "from_tick,to_tick,intent,achieved_forward,achieved_up,achieved_right,axial_depth")?;
    let mut previous_motion = None;
    for _ in 0..options.ticks {
        let packet = controller.exchange(SensorFrame {
            state_tick: state.tick(), image: &frame, relative_motion: previous_motion.as_ref(),
        })?;
        let transition = observer.advance(&state, packet.intent.action(), &mut frame)?;
        let label = evaluator.center_depth(&transition.next, settings.range)?;
        let depth = match label {
            DepthLabel::Surface { axial_map_units } => axial_map_units.to_string(),
            DepthLabel::Miss => String::new(),
        };
        let Vec3 { x: forward, y: up, z: right } = transition.motion.achieved_body;
        writeln!(
            journal, "{},{},{:?},{forward},{up},{right},{depth}",
            packet.from_tick, transition.next.tick(), packet.intent,
        )?;
        previous_motion = Some(transition.motion);
        state = transition.next;
    }
    save_frame(&options.out.join("final.pgm"), &frame)?;
    journal.flush()?;
    println!("Completed {} ticks. Frames and journal are in {}", state.tick(), options.out.display());
    Ok(())
}
