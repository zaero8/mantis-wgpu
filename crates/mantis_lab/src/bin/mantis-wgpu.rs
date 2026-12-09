use mantis_cpu_renderer::Vec3 as RenderVec;
use mantis_lab::{
    controller::{SensorFrame, SensorResolution},
    gpu::GpuStub,
    lif,
    lif_gpu::LifGpu,
    raster::{Scene, Shading},
    default_data_parent, default_results_dir, Arena, DepthLabel, GrayFrame, SensorSettings,
};
use mantis_world::{InlinePolicy, MapSpawn, Vec3, WorldConfig};
use std::{
    collections::HashSet,
    env,
    error::Error,
    ffi::{OsStr, OsString},
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::{Path, PathBuf},
    str::FromStr,
    time::{Duration, Instant},
};

use mantis_lab::model_store as checkpoints;

#[path = "pipeline/learning.rs"]
mod learning;
#[path = "pipeline/interrupt.rs"]
mod interrupt;
#[path = "pipeline/menu.rs"]
mod menu;

const CORRIDOR: &[u8] = include_bytes!("../../fixtures/training_corridor.bsp");
const CALIBRATION_ROOM: &[u8] = include_bytes!("../../fixtures/calibration_room.bsp");
const RASTER_CALIBRATION_ROOM: &[u8] = include_bytes!("../../fixtures/calibration_room_raster.bsp");
const MAX_MAP_BYTES: u64 = 64 * 1024 * 1024;
const USAGE: &str = "\
Usage: mantis-wgpu [OPTIONS]
       mantis-wgpu menu [--models-dir DIR]
       mantis-wgpu learn --help
       mantis-wgpu eval --model NAME[@REVISION] [--arena hall|hall-moving]
       mantis-wgpu models [--models-dir DIR] [--show NAME[@REVISION]]
       mantis-wgpu --version

Commands:
    menu                       Open an interactive terminal menu.
    learn                      Train a saved LIF model. See learn --help.
    eval                       Score a frozen model on the held-out hall.
    models                     List saved models and their latest revisions.

Options:
    -h, --help                 Show this help and exit.
    -V, --version              Print the project version and exit.
    --controller lif|scripted  Select the controller (default: lif).
    --renderer gpu|cpu         Select the raster or point-ray renderer.
    --calibration              Use the bundled calibration room.
    --map PATH                 Load an extracted BSP29 map.
    --world-only               Omit inline brush models from the world.
    --spawn X Y Z YAW_DEG      Override the map spawn in EVO Y-up coordinates.
    --sensor 65x33|129x65|513x257
                               Set the grayscale image resolution.
    --neurons 384|768|1536|8192|128k
                               Select a LIF population (128k = 129024).
    --lif-feedback             Learn from CPU labels in the LIF calibration room.
    --model NAME[@REVISION]    Use a saved or built-in LIF checkpoint for this trial.
    --models-dir DIR           Override the model root for --model.
    --palette PATH             Use a 768-byte Quake RGB palette (GPU renderer).
    --no-pvs                   Skip BSP visibility filtering (GPU renderer).
    --ticks N                  Run N fixed ticks (default: 48).
    --out DIR                  Override the default mantis-data/results directory.

Default run: GPU rasterization, 513x257 sensor, 8192 LIF neurons, 48 ticks in the calibration room.
The scripted controller defaults to CPU rendering at 65x33 in the bundled corridor.
See documentation/CLI.md for defaults, restrictions, and examples.";

#[derive(Clone, Copy, PartialEq, Eq)]
enum ControllerKind {
    Scripted,
    Lif,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RendererKind {
    Cpu,
    Gpu,
}

enum Controller {
    Scripted(GpuStub),
    Lif(LifGpu),
}

struct Options {
    map: Option<PathBuf>,
    inline: InlinePolicy,
    spawn: Option<MapSpawn>,
    ticks: u32,
    out: PathBuf,
    reserve_output: bool,
    model: Option<String>,
    models_dir: Option<PathBuf>,
    controller: ControllerKind,
    calibration: bool,
    feedback: bool,
    sensor: SensorResolution,
    population: lif::Population,
    renderer: RendererKind,
    palette: Option<PathBuf>,
    pvs: bool,
}

fn unique_flag(seen: &mut HashSet<OsString>, arg: &OsStr) -> io::Result<()> {
    let flag = if arg == "--memory-dir" { OsStr::new("--models-dir") } else { arg };
    if seen.insert(flag.to_owned()) {
        Ok(())
    } else {
        Err(io::Error::new(io::ErrorKind::InvalidInput, format!("repeated option {}", flag.to_string_lossy())))
    }
}

fn option_value(args: &mut impl Iterator<Item = OsString>, flag: &str) -> io::Result<OsString> {
    args.next().ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{flag} needs a value")))
}

fn parse_value<T: FromStr>(value: &OsStr, flag: &str, expected: &str) -> io::Result<T> {
    value.to_str().and_then(|text| text.parse().ok()).ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("{flag} requires {expected}"))
    })
}

fn parse_ticks(value: &OsStr) -> io::Result<u32> {
    let ticks = parse_value(value, "--ticks", "a positive integer")?;
    if ticks == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--ticks must be positive"));
    }
    Ok(ticks)
}

fn spawn_component(value: &OsStr) -> io::Result<f64> {
    let component: f64 = parse_value(value, "--spawn", "four finite numbers")?;
    if !component.is_finite() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--spawn requires four finite numbers"));
    }
    Ok(component)
}

fn parse_args(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>, Box<dyn Error>> {
    let mut options = Options {
        map: None, inline: InlinePolicy::Reject, spawn: None, ticks: 48, out: PathBuf::new(),
        reserve_output: true, model: None, models_dir: None,
        controller: ControllerKind::Lif, calibration: false, feedback: false,
        sensor: SensorResolution::High, population: lif::Population::Tiles128,
        renderer: RendererKind::Gpu, palette: None, pvs: true,
    };
    let mut out = None;
    let mut sensor_selected = false;
    let mut renderer_selected = false;
    let mut population_selected = false;
    let mut seen = HashSet::new();
    while let Some(arg) = args.next() {
        unique_flag(&mut seen, &arg)?;
        let flag = arg.to_str().unwrap_or_default();
        match arg.to_str() {
            Some("--help" | "-h") => return Ok(None),
            Some("--controller") => {
                options.controller = match option_value(&mut args, flag)?.to_str() {
                    Some("scripted") => ControllerKind::Scripted,
                    Some("lif") => ControllerKind::Lif,
                    _ => return Err("--controller must be scripted or lif".into()),
                };
            }
            Some("--sensor") => {
                options.sensor = match option_value(&mut args, flag)?.to_str() {
                    Some("65x33") => SensorResolution::Baseline,
                    Some("129x65") => SensorResolution::Compact,
                    Some("513x257") => SensorResolution::High,
                    _ => return Err("--sensor must be 65x33, 129x65 or 513x257".into()),
                };
                sensor_selected = true;
            }
            Some("--renderer") => {
                options.renderer = match option_value(&mut args, flag)?.to_str() {
                    Some("cpu") => RendererKind::Cpu,
                    Some("gpu") => RendererKind::Gpu,
                    _ => return Err("--renderer must be cpu or gpu".into()),
                };
                renderer_selected = true;
            }
            Some("--palette") => options.palette = Some(option_value(&mut args, flag)?.into()),
            Some("--no-pvs") => options.pvs = false,
            Some("--neurons") => {
                options.population = match option_value(&mut args, flag)?.to_str() {
                    Some("384") => lif::Population::Baseline,
                    Some("768") => lif::Population::Tiles16,
                    Some("1536") => lif::Population::Tiles32,
                    Some("8192") => lif::Population::Tiles128,
                    Some("128k" | "129024") => lif::Population::Wide,
                    _ => return Err("--neurons must be 384, 768, 1536, 8192 or 128k".into()),
                };
                population_selected = true;
            }
            Some("--calibration") => options.calibration = true,
            Some("--lif-feedback") => options.feedback = true,
            Some("--map") => options.map = Some(option_value(&mut args, flag)?.into()),
            Some("--world-only") => options.inline = InlinePolicy::WorldOnly,
            Some("--ticks") => options.ticks = parse_ticks(&option_value(&mut args, flag)?)?,
            Some("--out") => out = Some(PathBuf::from(option_value(&mut args, flag)?)),
            Some("--model") => {
                options.model = Some(option_value(&mut args, flag)?.into_string()
                    .map_err(|_| "--model needs a UTF-8 checkpoint name")?);
            }
            Some("--models-dir") => options.models_dir = Some(option_value(&mut args, flag)?.into()),
            Some("--spawn") => {
                let mut coordinates = [0.0_f64; 4];
                for coordinate in &mut coordinates {
                    *coordinate = spawn_component(&option_value(&mut args, flag)?)?;
                }
                let [x, y, z, degrees] = coordinates;
                options.spawn = Some(MapSpawn { position: Vec3::new(x, y, z), yaw: degrees.to_radians() });
            }
            _ => return Err(format!("unknown option {:?}\n{USAGE}", arg).into()),
        }
    }
    if options.calibration && options.map.is_some() {
        return Err("--calibration and --map select different arenas".into());
    }
    if options.controller == ControllerKind::Scripted {
        if population_selected && options.population != lif::Population::Baseline {
            return Err("--neurons needs --controller lif".into());
        }
        options.population = lif::Population::Baseline;
        if !renderer_selected {
            options.renderer = RendererKind::Cpu;
        }
        if options.renderer == RendererKind::Gpu {
            return Err("--renderer gpu needs --controller lif".into());
        }
        if !sensor_selected {
            options.sensor = SensorResolution::Baseline;
        }
    } else if options.map.is_none() {
        options.calibration = true;
    }
    if options.feedback && (!options.calibration || options.controller != ControllerKind::Lif) {
        return Err("--lif-feedback needs the LIF calibration room".into());
    }
    if options.renderer == RendererKind::Cpu && (options.palette.is_some() || !options.pvs) {
        return Err("--palette and --no-pvs apply to --renderer gpu".into());
    }
    if !options.population.supports(options.sensor) {
        return Err("--neurons 128k needs --sensor 513x257".into());
    }
    if options.model.is_some()
        && (options.controller != ControllerKind::Lif
            || options.sensor != SensorResolution::High || options.population != lif::Population::Tiles128)
    {
        return Err("--model needs the LIF controller, 513x257 sensor, and 8192 neurons".into());
    }
    if options.models_dir.is_some() && options.model.is_none() {
        return Err("--models-dir applies to trials with --model".into());
    }
    options.reserve_output = out.is_none();
    options.out = match out {
        Some(path) => path,
        None => default_results_dir()?,
    };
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

fn read_palette(path: &PathBuf) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    File::open(path)?.take(769).read_to_end(&mut bytes)?;
    if bytes.len() != 768 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "expected a 768-byte Quake RGB palette"));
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
    let mut file = BufWriter::new(File::create_new(path)?);
    frame.write_pgm(&mut file)?;
    file.flush()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1).peekable();
    match args.peek().and_then(|arg| arg.to_str()) {
        Some("menu") => {
            args.next();
            match args.next() {
                None => {
                    let root = default_data_parent()?;
                    fs::create_dir_all(&root).map_err(|error| {
                        io::Error::new(error.kind(), format!("create data folder {}: {error}", root.display()))
                    })?;
                    menu::run(root.join("models"))
                }
                Some(arg) if matches!(arg.to_str(), Some("--help" | "-h")) && args.next().is_none() => {
                    println!("{USAGE}");
                    Ok(())
                }
                Some(arg) if arg == "--models-dir" => {
                    let root = option_value(&mut args, "--models-dir")?.into();
                    if args.next().is_some() {
                        return Err("usage: mantis-wgpu menu [--models-dir DIR]".into());
                    }
                    menu::run(root)
                }
                Some(_) => Err("usage: mantis-wgpu menu [--models-dir DIR]".into()),
            }
        }
        Some("models") => {
            args.next();
            learning::list_models(args)
        }
        Some("eval") => {
            args.next();
            learning::evaluate(args)
        }
        Some("learn") => {
            args.next();
            if let Some(options) = learning::parse(args)? {
                learning::run(options, || Ok(learning::BatchEnd::SaveAndStop))?;
            } else {
                println!("{}", learning::USAGE);
            }
            Ok(())
        }
        Some("--version" | "-V") => {
            args.next();
            if args.next().is_some() {
                return Err("--version takes no additional arguments".into());
            }
            println!("mantis-wgpu {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        _ => {
            if let Some(options) = parse_args(args)? {
                run(options)?;
            } else {
                println!("{USAGE}");
            }
            Ok(())
        }
    }
}

fn run(mut options: Options) -> Result<(), Box<dyn Error>> {
    let checkpoint = options.model.as_deref()
        .map(|source| learning::trial_checkpoint(options.models_dir.clone(), source)).transpose()?;
    if options.reserve_output {
        options.out = fresh_output(&options.out, "trial")?;
    }
    fs::create_dir_all(&options.out)?;
    for name in ["start.pgm", "final.pgm", "trial.csv", "lif_predictions.csv", "complete"] {
        let path = options.out.join(name);
        match fs::symlink_metadata(&path) {
            Ok(_) => return Err(format!("trial output already exists at {}", path.display()).into()),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    let mut record = File::create_new(options.out.join("run.txt"))?;
    writeln!(record, "version={}", env!("CARGO_PKG_VERSION"))?;
    writeln!(record, "ticks={}", options.ticks)?;
    let [width, height] = options.sensor.dimensions();
    writeln!(record, "sensor={width}x{height}\nneurons={}", options.population.neurons())?;
    if let Some(checkpoint) = &checkpoint {
        writeln!(record, "model={}\nweights_fnv1a64={:016x}", checkpoint.id,
            checkpoints::weights_fingerprint(&checkpoint.weights))?;
    }
    record.flush()?;
    let mut config = WorldConfig::default();
    if options.calibration {
        config.walk_speed = 120.0;
    }
    let gpu_render = options.renderer == RendererKind::Gpu;
    let arena = match &options.map {
        Some(path) => Arena::prepare_with_policy(read_map(path)?, config, options.inline)?,
        None if options.calibration && gpu_render => Arena::prepare(RASTER_CALIBRATION_ROOM, config)?,
        None if options.calibration => Arena::prepare(CALIBRATION_ROOM, config)?,
        None => Arena::prepare_with_policy(CORRIDOR, config, options.inline)?,
    };
    let info = arena.map_info();
    if info.inline_models != 0 {
        eprintln!("World-only mode omits {} inline BSP models.", info.inline_models);
    }
    let spawn = options.spawn.or(info.player_start).or_else(|| {
        options.calibration.then_some(MapSpawn { position: Vec3::new(0.0, 24.03125, 0.0), yaw: 0.0 })
    }).ok_or("BSP has no usable info_player_start; supply --spawn in EVO Y-up coordinates")?;
    let mut state = arena.world().spawn(spawn.position, spawn.yaw)?;
    let settings = SensorSettings {
        focal_pixels: options.sensor.focal_pixels(), range: f64::from(lif::DEFAULT_DEPTH_RANGE), background: 0,
    };
    let [width, height] = options.sensor.dimensions();
    println!("Sensor: {width} × {height}, focal length {} pixels", settings.focal_pixels);
    let raster_scene = if gpu_render {
        let palette = options.palette.as_ref().map(read_palette).transpose()?;
        let scene = Scene::from_bsp29(arena.source_bytes(), palette.as_deref())?;
        println!("BSP raster scene: {} world faces, PVS {}", scene.surface_count(),
            if options.pvs { "enabled" } else { "disabled" });
        Some(scene)
    } else {
        None
    };
    let mut observer = arena.observer(settings, |point| {
        if options.calibration {
            let RenderVec(_, height, right) = point;
            lif::calibration_luminance(right as f32, (46.03125 - height) as f32, 203)
        } else {
            procedural_luminance(point)
        }
    })?;
    let mut evaluator = arena.evaluator();
    let mut frame = GrayFrame::new(options.sensor.dimensions())?;
    if !gpu_render {
        observer.capture(&state, &mut frame)?;
    }

    let mut controller = match options.controller {
        ControllerKind::Scripted => Controller::Scripted(GpuStub::connect_for(options.sensor)?),
        ControllerKind::Lif => {
            let weights = if let Some(checkpoint) = checkpoint {
                println!("Trial model {} ({:016x})", checkpoint.id,
                    checkpoints::weights_fingerprint(&checkpoint.weights));
                checkpoint.weights
            } else {
                let start = Instant::now();
                let model = lif::calibrate_population(options.sensor, options.population)
                    .ok_or("LIF population is incompatible with the selected sensor")?;
                println!(
                    "LIF {} neurons, planar calibration in {:.2}s: {} training pairs, {}/{} estimates, MAE {:?} vs constant {:.2}",
                    options.population.neurons(), start.elapsed().as_secs_f64(), model.training_pairs, model.evaluated_pairs,
                    model.held_out_pairs, model.held_out_mae, model.constant_mae,
                );
                model.weights
            };
            let mut gpu = LifGpu::connect_population(&weights, options.sensor, options.population)?;
            if let Some(scene) = raster_scene {
                let shading = if options.calibration { Shading::Calibration } else { Shading::BakedLight };
                gpu.attach_raster(scene, settings.range as f32, settings.background, shading, options.pvs)?;
                gpu.capture_raster(observer.camera(&state)?, &mut frame)?;
            }
            Controller::Lif(gpu)
        }
    };
    let adapter = match &controller {
        Controller::Scripted(backend) => backend.adapter_info(),
        Controller::Lif(backend) => backend.adapter_info(),
    };
    println!("wgpu adapter: {} ({:?}, {:?})", adapter.name, adapter.backend, adapter.device_type);

    save_frame(&options.out.join("start.pgm"), &frame)?;
    let mut journal = BufWriter::new(File::create_new(options.out.join("trial.csv"))?);
    writeln!(journal, "from_tick,to_tick,intent,achieved_forward,achieved_up,achieved_right,axial_depth")?;
    let mut predictions = if matches!(&controller, Controller::Lif(_)) {
        let mut file = BufWriter::new(File::create_new(options.out.join("lif_predictions.csv"))?);
        writeln!(file, "observation_tick,status,predicted_depth,reference_depth,updated")?;
        Some(file)
    } else {
        None
    };
    let mut previous_motion = None;
    let mut render_time = Duration::ZERO;
    let mut physics_time = Duration::ZERO;
    let mut exchange_time = Duration::ZERO;
    let mut raster_draws = 0u64;
    let mut raster_triangles = 0u64;
    let trial_started = Instant::now();
    let mut reference = if matches!(&controller, Controller::Lif(_)) {
        evaluator.center_depth(&state, settings.range)?
    } else {
        DepthLabel::Miss
    };
    for _ in 0..options.ticks {
        let input = SensorFrame {
            state_tick: state.tick(), image: &frame, relative_motion: previous_motion.as_ref(),
        };
        let exchange_started = Instant::now();
        let packet = match &mut controller {
            Controller::Scripted(backend) => {
                let packet = backend.exchange(input)?;
                exchange_time += exchange_started.elapsed();
                packet
            }
            Controller::Lif(backend) => {
                let prediction = if gpu_render {
                    let prediction = backend.exchange_raster(state.tick(), previous_motion.as_ref(), observer.camera(&state)?)?;
                    let stats = backend.last_draws();
                    raster_draws += stats.draws as u64;
                    raster_triangles += u64::from(stats.triangles);
                    prediction
                } else {
                    backend.exchange(input)?
                };
                exchange_time += exchange_started.elapsed();
                let reference = match reference {
                    DepthLabel::Surface { axial_map_units } => Some(axial_map_units),
                    DepthLabel::Miss => None,
                };
                let updated = match reference {
                    Some(depth) if options.feedback => backend.apply_feedback(state.tick(), depth as f32)?,
                    _ => false,
                };
                if let Some(file) = &mut predictions {
                    let estimate = prediction.depth.map(|depth| depth.to_string()).unwrap_or_default();
                    let reference = reference.map(|depth| depth.to_string()).unwrap_or_default();
                    writeln!(file, "{},{:?},{estimate},{reference},{updated}", state.tick(), prediction.status)?;
                }
                prediction.packet
            }
        };
        let physics_started = Instant::now();
        let transition = arena.world().step(&state, packet.intent.action())?;
        physics_time += physics_started.elapsed();
        if !gpu_render {
            let render_started = Instant::now();
            observer.capture(&transition.next, &mut frame)?;
            render_time += render_started.elapsed();
        }
        reference = evaluator.center_depth(&transition.next, settings.range)?;
        let depth = match reference {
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
    let trial_time = trial_started.elapsed();
    if let Controller::Lif(backend) = &mut controller {
        if gpu_render {
            backend.capture_raster(observer.camera(&state)?, &mut frame)?;
        }
    }
    save_frame(&options.out.join("final.pgm"), &frame)?;
    journal.flush()?;
    if let Some(file) = &mut predictions {
        file.flush()?;
    }
    let average_ms = |elapsed: Duration| elapsed.as_secs_f64() * 1000.0 / f64::from(options.ticks);
    if gpu_render {
        println!(
            "Mean per tick: physics {:.3} ms, raster + controller exchange {:.3} ms, full loop {:.3} ms; {:.1} draws, {:.1} triangles",
            average_ms(physics_time), average_ms(exchange_time), average_ms(trial_time),
            raster_draws as f64 / f64::from(options.ticks), raster_triangles as f64 / f64::from(options.ticks),
        );
    } else {
        println!(
            "Mean per tick: physics {:.3} ms, CPU render {:.3} ms, controller exchange {:.3} ms, full loop {:.3} ms",
            average_ms(physics_time), average_ms(render_time), average_ms(exchange_time), average_ms(trial_time),
        );
    }
    File::create_new(options.out.join("complete"))?;
    println!("Completed {} ticks. Frames and journal are in {}", state.tick(), options.out.display());
    Ok(())
}

fn fresh_output(root: &Path, name: &str) -> io::Result<PathBuf> {
    fs::create_dir_all(root)?;
    for index in 1..=u32::MAX {
        let path = root.join(format!("{name}-{index:03}"));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error),
        }
    }
    Err(io::Error::new(io::ErrorKind::AlreadyExists, "all numbered run directories are in use"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(args: &[&str]) -> Options {
        parse_args(args.iter().copied().map(OsString::from)).unwrap().unwrap()
    }

    #[test]
    fn default_run_matches_the_validated_gpu_calibration() {
        let default = options(&[]);
        let explicit = options(&[
            "--controller", "lif", "--renderer", "gpu", "--calibration",
            "--sensor", "513x257", "--neurons", "8192",
        ]);
        assert!(default.controller == explicit.controller);
        assert!(default.renderer == explicit.renderer);
        assert_eq!(default.sensor, explicit.sensor);
        assert_eq!(default.population, explicit.population);
        assert_eq!(default.population.neurons(), 8192);
        assert!(default.calibration && explicit.calibration);
        assert!(default.map.is_none() && !default.feedback && default.pvs);
        assert_eq!(default.ticks, 48);
    }

    #[test]
    fn scripted_run_keeps_the_cpu_corridor_defaults() {
        let scripted = options(&["--controller", "scripted"]);
        assert!(scripted.renderer == RendererKind::Cpu);
        assert_eq!(scripted.sensor, SensorResolution::Baseline);
        assert!(!scripted.calibration);
    }

    #[test]
    fn explicit_map_and_presets_override_the_default_run() {
        let map = options(&["--renderer", "cpu", "--map", "trial.bsp", "--sensor", "129x65", "--neurons", "384"]);
        assert!(map.renderer == RendererKind::Cpu);
        assert_eq!(map.map.as_deref(), Some(Path::new("trial.bsp")));
        assert!(!map.calibration);
        assert_eq!(map.sensor, SensorResolution::Compact);
        assert_eq!(map.population.neurons(), 384);
    }

    #[test]
    fn results_default_to_the_portable_root_and_accept_an_override() {
        let root = env::var_os("MANTIS_DATA_DIR").filter(|path| !path.is_empty())
            .map(PathBuf::from).unwrap_or_else(|| env::current_exe().unwrap().parent().unwrap().join("mantis-data"));
        assert_eq!(options(&[]).out, root.join("results"));
        assert_eq!(options(&["--out", "my-results"]).out, PathBuf::from("my-results"));
    }

    #[test]
    fn invalid_spawn_ticks_and_duplicate_flags_report_the_option() {
        for (args, flag) in [
            (&["--spawn", "NaN", "0", "0", "0"][..], "--spawn"),
            (&["--spawn", "0", "0", "inf", "0"][..], "--spawn"),
            (&["--ticks", "invalid"][..], "--ticks"),
            (&["--ticks", "1", "--ticks", "2"][..], "repeated option --ticks"),
        ] {
            let result = parse_args(args.iter().copied().map(OsString::from));
            assert!(matches!(result, Err(error) if error.to_string().contains(flag)));
        }
    }
}
