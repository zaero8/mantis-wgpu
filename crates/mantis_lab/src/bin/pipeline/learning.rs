use super::{RASTER_CALIBRATION_ROOM, checkpoints::{self, BASELINE, Checkpoint, Encoding, Id, Progress, Store}, hall};
use mantis_lab::{
    Arena, DepthLabel, SensorSettings, controller::SensorResolution, default_results_dir,
    lif::{self, Population}, lif_gpu::LifGpu, raster::{Scene, Shading},
};
use mantis_world::{MapSpawn, Vec3, WorldConfig};
use std::{error::Error, ffi::OsString, fmt, io::{self, Write}, path::{Path, PathBuf}};

const SENSOR: SensorResolution = SensorResolution::High;
const POPULATION: Population = Population::Tiles128;
const TICKS: u32 = 48;
const HALL_LEARNING_RATE: f32 = 0.016;
const SETTINGS: SensorSettings = SensorSettings { focal_pixels: SENSOR.focal_pixels(), range: 384.0, background: 0 };
pub(super) const USAGE: &str = "\
Usage: mantis-wgpu learn --mode clone|continue --model NAME [OPTIONS]

    --mode clone|continue      Start a new model or continue the latest saved revision.
    --model NAME               Destination model. The name baseline is reserved.
    --from MODEL[@REVISION]    Clone source (default: baseline).
    --checkpoint full|delta    Save full or prefer sparse delta checkpoints (default: full).
    --arena calibration|hall|hall-moving
                               Select the original room, static hall, or moving-brush hall.
    --learning-rate RATE       Positive finite rate (default: 0.016 for halls, 0.08 for calibration).
    --episodes N               Episodes in this session (default: 10).
    --checkpoint-every N       Autosave after N episodes (default: 10, 0 disables autosave).
    --models-dir DIR           Override the sibling models directory (alias: --memory-dir).
    -h, --help                 Show this help and exit.

All learning arenas use GPU rendering at 513x257 and 8192 LIF neurons. The hall uses one scripted probe per episode.
A completed session saves a final checkpoint. See documentation/CLI.md for examples.";

const EVAL_USAGE: &str = "\
Usage: mantis-wgpu eval --model NAME[@REVISION] [--arena hall|hall-moving] [--models-dir DIR]
Score frozen weights on the held-out hall (default: hall). Prints CSV to stdout and a summary to stderr.";

const MODELS_USAGE: &str = "Usage: mantis-wgpu models [--models-dir DIR]
List saved models and their latest revisions.";

pub(super) fn default_models_dir() -> PathBuf {
    let results_dir = default_results_dir();
    models_dir(results_dir.parent().expect("results directory has a parent"))
}

fn models_dir(parent: &Path) -> PathBuf {
    let current = parent.join("models");
    let legacy = parent.join("mantis-wgpu-memory");
    if matches!(current.try_exists(), Ok(false)) && legacy.is_dir() {
        legacy
    } else {
        current
    }
}

pub(super) struct ModelSummary {
    pub id: Id,
    pub progress: io::Result<Progress>,
}

impl fmt::Display for ModelSummary {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(output, "{}", self.id)?;
        match &self.progress {
            Ok(_) if self.id.name == BASELINE => write!(output, "  built-in baseline"),
            Ok(progress) => write!(output, "  {} episodes", progress.episodes),
            Err(error) => write!(output, "  unavailable ({error})"),
        }
    }
}

pub(super) fn model_catalog(root: &Path) -> io::Result<Vec<ModelSummary>> {
    let store = Store::new(root.to_path_buf(), POPULATION.neurons() + 1);
    let mut models: Vec<_> = store.model_heads()?.into_iter().map(|id| {
        let progress = store.load(&id).map(|checkpoint| checkpoint.progress);
        ModelSummary { id, progress }
    }).collect();
    if models.iter().all(|model| model.id.name != BASELINE) {
        models.push(ModelSummary {
            id: Id { name: BASELINE.to_owned(), revision: 1 },
            progress: Ok(Progress::default()),
        });
    }
    models.sort_by(|left, right| {
        (left.id.name != BASELINE, &left.id.name).cmp(&(right.id.name != BASELINE, &right.id.name))
    });
    Ok(models)
}

pub(super) fn list_models(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let option = args.next();
    let root = match option.as_deref().and_then(|arg| arg.to_str()) {
        Some("-h" | "--help") if args.next().is_none() => {
            println!("{MODELS_USAGE}");
            return Ok(());
        }
        Some("--models-dir" | "--memory-dir") => {
            PathBuf::from(args.next().ok_or("--models-dir needs a path")?)
        }
        None if option.is_none() => default_models_dir(),
        _ => return Err(MODELS_USAGE.into()),
    };
    if args.next().is_some() {
        return Err(MODELS_USAGE.into());
    }
    let models = model_catalog(&root)?;
    println!("Models in {}", root.display());
    for model in models {
        println!("  {model}");
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Clone(Source),
    Continue,
}

#[derive(Debug, PartialEq, Eq)]
struct Source {
    name: String,
    revision: Option<u64>,
}

impl Source {
    fn parse(value: &str) -> Result<Self, Box<dyn Error>> {
        let (name, revision) = match value.split_once('@') {
            Some((name, revision)) => {
                let revision = revision.parse::<u64>()?;
                if revision == 0 {
                    return Err("checkpoint revisions start at 1".into());
                }
                (name, Some(revision))
            }
            None => (value, None),
        };
        checkpoints::validate_name(name)?;
        Ok(Self { name: name.to_owned(), revision })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TrainingArena {
    Calibration,
    Hall,
    MovingHall,
}

impl fmt::Display for TrainingArena {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        output.write_str(match self {
            Self::Calibration => "calibration",
            Self::Hall => "hall",
            Self::MovingHall => "hall-moving",
        })
    }
}

pub(super) struct Options {
    mode: Mode,
    model: String,
    format: Encoding,
    arena: TrainingArena,
    learning_rate: f32,
    episodes: u64,
    checkpoint_every: u64,
    root: PathBuf,
}

pub(super) fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>, Box<dyn Error>> {
    let mut mode = None;
    let mut model = None;
    let mut from = None;
    let mut format = Encoding::Full;
    let mut arena = TrainingArena::Calibration;
    let mut learning_rate = None;
    let mut episodes = 10;
    let mut checkpoint_every = 10;
    let mut root = None;
    let string = |args: &mut dyn Iterator<Item = OsString>| -> Result<String, Box<dyn Error>> {
        args.next().ok_or("missing learning option value")?.into_string()
            .map_err(|_| "expected a UTF-8 learning option value".into())
    };
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--mode") => mode = Some(string(&mut args)?),
            Some("--model") => model = Some(string(&mut args)?),
            Some("--from") => from = Some(Source::parse(&string(&mut args)?)?),
            Some("--checkpoint") => format = string(&mut args)?.parse()?,
            Some("--arena") => arena = match string(&mut args)?.as_str() {
                "calibration" => TrainingArena::Calibration,
                "hall" => TrainingArena::Hall,
                "hall-moving" => TrainingArena::MovingHall,
                _ => return Err("--arena must be calibration, hall, or hall-moving".into()),
            },
            Some("--learning-rate") => {
                let rate: f32 = string(&mut args)?.parse()
                    .map_err(|_| "--learning-rate must be a positive finite number")?;
                if !rate.is_finite() || rate <= 0.0 {
                    return Err("--learning-rate must be a positive finite number".into());
                }
                learning_rate = Some(rate);
            }
            Some("--episodes") => episodes = string(&mut args)?.parse()?,
            Some("--checkpoint-every") => checkpoint_every = string(&mut args)?.parse()?,
            Some("--models-dir" | "--memory-dir") => root = Some(args.next().ok_or("--models-dir needs a path")?.into()),
            _ => return Err(format!("unknown learning option {:?}\n{USAGE}", arg).into()),
        }
    }
    let model = model.ok_or("--model is required")?;
    checkpoints::validate_name(&model)?;
    if model == BASELINE {
        return Err("baseline is reserved for the built-in starting model".into());
    }
    if episodes == 0 {
        return Err("--episodes must be positive".into());
    }
    let mode = match (mode.as_deref(), from) {
        (Some("clone"), from) => Mode::Clone(from.unwrap_or(Source { name: BASELINE.to_owned(), revision: None })),
        (Some("continue"), None) => Mode::Continue,
        (Some("continue"), Some(_)) => return Err("--from applies to clone mode only".into()),
        _ => return Err("--mode must be clone or continue".into()),
    };
    let learning_rate = learning_rate.unwrap_or(match arena {
        TrainingArena::Calibration => lif::LEARNING_RATE,
        TrainingArena::Hall | TrainingArena::MovingHall => HALL_LEARNING_RATE,
    });
    let root = root.unwrap_or_else(default_models_dir);
    Ok(Some(Options { mode, model, format, arena, learning_rate, episodes, checkpoint_every, root }))
}

pub(super) enum BatchEnd {
    KeepTraining,
    SaveAndContinue,
    SaveAndStop,
}

enum TrainingWorld {
    Calibration(Arena),
    Hall(hall::Hall),
}

pub(super) fn run(
    options: Options, mut on_batch_end: impl FnMut() -> io::Result<BatchEnd>,
) -> Result<(), Box<dyn Error>> {
    let store = Store::new(options.root.clone(), POPULATION.neurons() + 1);
    let mut saved = match (&options.mode, store.latest(&options.model)?) {
        (Mode::Clone(source), None) => load_source(&store, source)?,
        (Mode::Clone(_), Some(_)) => return Err(format!("model {} already exists; use continue or choose a new name", options.model).into()),
        (Mode::Continue, Some(id)) => store.load(&id)?,
        (Mode::Continue, None) => return Err(format!("model {} has no checkpoints; use clone to create it", options.model).into()),
    };
    let mut progress = saved.progress;
    let (world, scene, shading) = match options.arena {
        TrainingArena::Calibration => {
            let arena = Arena::prepare(RASTER_CALIBRATION_ROOM, world_config())?;
            let scene = Scene::from_bsp29(arena.source_bytes(), None)?;
            (TrainingWorld::Calibration(arena), scene, Shading::Calibration)
        }
        TrainingArena::Hall | TrainingArena::MovingHall => {
            let motion = if options.arena == TrainingArena::Hall { hall::Motion::Static } else { hall::Motion::Moving };
            let hall = hall::Hall::prepare(hall::Split::Train, motion, world_config())?;
            let scene = hall.scene()?;
            (TrainingWorld::Hall(hall), scene, Shading::BakedLight)
        }
    };
    let mut gpu = connect_raster(scene, shading, &saved.weights)?;
    println!("Training {} from {} in {} ({})", options.model, saved.id, options.arena, gpu.adapter_info().name);
    println!("Learning rate {}", options.learning_rate);
    println!("Checkpoints in {}", options.root.display());

    let mut since_save = 0;
    loop {
        for _ in 0..options.episodes {
            let updates = match &world {
                TrainingWorld::Calibration(arena) => calibration_episode(arena, &mut gpu, options.learning_rate)?,
                TrainingWorld::Hall(hall) => {
                    let sample = hall.observe(SETTINGS, &mut gpu, progress.episodes)?;
                    let updated = gpu.apply_feedback_with_rate(
                        sample.prediction.packet.from_tick, sample.reference as f32, options.learning_rate,
                    )?;
                    updated as u64
                }
            };
            progress.updates = progress.updates.checked_add(updates).ok_or("training update count overflow")?;
            progress.episodes = progress.episodes.checked_add(1).ok_or("training episode count overflow")?;
            since_save += 1;
            if options.checkpoint_every != 0 && since_save == options.checkpoint_every {
                saved = save(&store, &options, &gpu, &saved, progress)?;
                since_save = 0;
            }
        }
        println!("Completed {} total episodes and {} weight updates.", progress.episodes, progress.updates);
        match on_batch_end()? {
            BatchEnd::KeepTraining => {}
            decision @ (BatchEnd::SaveAndContinue | BatchEnd::SaveAndStop) => {
                if since_save != 0 {
                    saved = save(&store, &options, &gpu, &saved, progress)?;
                    since_save = 0;
                }
                if matches!(decision, BatchEnd::SaveAndStop) {
                    return Ok(());
                }
            }
        }
    }
}

fn world_config() -> WorldConfig {
    WorldConfig { walk_speed: 120.0, ..WorldConfig::default() }
}

fn connect_raster(scene: Scene, shading: Shading, weights: &[f32]) -> Result<LifGpu, Box<dyn Error>> {
    let mut gpu = LifGpu::connect_population(weights, SENSOR, POPULATION)?;
    gpu.attach_raster(scene, SETTINGS.range as f32, SETTINGS.background, shading, true)?;
    Ok(gpu)
}

fn calibration_episode(
    arena: &Arena, gpu: &mut LifGpu, learning_rate: f32,
) -> Result<u64, Box<dyn Error>> {
    let spawn = arena.map_info().player_start.unwrap_or(MapSpawn {
        position: Vec3::new(0.0, 24.03125, 0.0), yaw: 0.0,
    });
    let observer = arena.observer(SETTINGS, |_| 0)?;
    let mut evaluator = arena.evaluator();
    let mut state = arena.world().spawn(spawn.position, spawn.yaw)?;
    let mut motion = None;
    let mut updates = 0;
    gpu.reset();
    for _ in 0..TICKS {
        let prediction = gpu.exchange_raster(state.tick(), motion.as_ref(), observer.camera(&state)?)?;
        if let DepthLabel::Surface { axial_map_units } = evaluator.center_depth(&state, SETTINGS.range)? {
            updates += gpu.apply_feedback_with_rate(state.tick(), axial_map_units as f32, learning_rate)? as u64;
        }
        let transition = arena.world().step(&state, prediction.packet.intent.action())?;
        motion = Some(transition.motion);
        state = transition.next;
    }
    Ok(updates)
}

pub(super) fn evaluate(mut args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    let mut source = None;
    let mut root = None;
    let mut motion = hall::Motion::Static;
    while let Some(arg) = args.next() {
        match arg.to_str() {
            Some("--help" | "-h") => {
                println!("{EVAL_USAGE}");
                return Ok(());
            }
            Some("--model") => {
                let name = args.next().ok_or("--model needs a name or revision")?;
                source = Some(Source::parse(name.to_str().ok_or("--model requires a UTF-8 name")?)?);
            }
            Some("--arena") => motion = match args.next().as_deref().and_then(|arg| arg.to_str()) {
                Some("hall") => hall::Motion::Static,
                Some("hall-moving") => hall::Motion::Moving,
                _ => return Err("eval --arena must be hall or hall-moving".into()),
            },
            Some("--models-dir" | "--memory-dir") => {
                root = Some(PathBuf::from(args.next().ok_or("--models-dir needs a path")?));
            }
            _ => return Err(format!("unknown eval option {arg:?}\n{EVAL_USAGE}").into()),
        }
    }
    let source = source.ok_or("--model is required for eval")?;
    let store = Store::new(root.unwrap_or_else(default_models_dir), POPULATION.neurons() + 1);
    let (id, weights) = match read_source(&store, &source)? {
        Some(checkpoint) => (checkpoint.id, checkpoint.weights),
        None => {
            let id = Id { name: BASELINE.to_owned(), revision: 1 };
            (id, calibrate_baseline()?)
        }
    };

    let hall = hall::Hall::prepare(hall::Split::HeldOut, motion, world_config())?;
    let mut gpu = connect_raster(hall.scene()?, Shading::BakedLight, &weights)?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    let moving = motion == hall::Motion::Moving;
    let brush_column = if moving { ",brush_x" } else { "" };
    writeln!(output, "model,probe,spawn_x,spawn_z,achieved_right,reference_depth,predicted_depth,status{brush_column}")?;
    let mut estimates = 0_u64;
    let mut error = 0.0;
    let mut constant_error = 0.0;
    // The median depth of the scripted training hall, fixed before evaluation.
    const CONSTANT_DEPTH: f64 = 64.0;
    for index in 0..hall.len() {
        let sample = hall.observe(SETTINGS, &mut gpu, index)?;
        if let Some(depth) = sample.prediction.depth {
            estimates += 1;
            error += (f64::from(depth) - sample.reference).abs();
            constant_error += (CONSTANT_DEPTH - sample.reference).abs();
        }
        let depth = sample.prediction.depth.map(|depth| depth.to_string()).unwrap_or_default();
        write!(output, "{id},{index},{},{},{},{},{depth},{:?}",
            sample.spawn.x, sample.spawn.z, sample.right, sample.reference, sample.prediction.status)?;
        if moving {
            write!(output, ",{}", sample.brush_x)?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    let suite = if moving { "moving-brush hall" } else { "hall" };
    eprintln!("{id}: {estimates}/{} estimates on the held-out {suite}", hall.len());
    if estimates > 0 {
        eprintln!("MAE {:.2} map units, constant {:.2} on those same probes",
            error / estimates as f64, constant_error / estimates as f64);
    }
    Ok(())
}

fn save(
    store: &Store, options: &Options, gpu: &LifGpu, parent: &Checkpoint, progress: Progress,
) -> Result<Checkpoint, Box<dyn Error>> {
    let revision = if parent.id.name == options.model {
        parent.id.revision.checked_add(1).ok_or("checkpoint revision overflow")?
    } else {
        1
    };
    let id = Id { name: options.model.clone(), revision };
    let (checkpoint, encoding) = store.save(id, progress, gpu.read_weights()?, Some(parent), options.format)?;
    println!("Saved {} ({encoding}) after {} total episodes.", checkpoint.id, progress.episodes);
    Ok(checkpoint)
}

// None is the built-in baseline before its first durable checkpoint.
fn read_source(store: &Store, source: &Source) -> io::Result<Option<Checkpoint>> {
    let id = match source.revision {
        Some(revision) => Some(Id { name: source.name.clone(), revision }),
        None => store.latest(&source.name)?,
    };
    if let Some(id) = id {
        match store.load(&id) {
            Ok(checkpoint) => return Ok(Some(checkpoint)),
            Err(error) if error.kind() == io::ErrorKind::NotFound && id.name == BASELINE && id.revision == 1 => {}
            Err(error) => return Err(error),
        }
    }
    if source.name != BASELINE {
        return Err(io::Error::new(io::ErrorKind::NotFound, format!("model {} has no checkpoints", source.name)));
    }
    Ok(None)
}

fn calibrate_baseline() -> Result<Vec<f32>, Box<dyn Error>> {
    let model = lif::calibrate_population(SENSOR, POPULATION).ok_or("incompatible built-in baseline")?;
    Ok(model.weights)
}

fn load_source(store: &Store, source: &Source) -> Result<Checkpoint, Box<dyn Error>> {
    if let Some(checkpoint) = read_source(store, source)? {
        return Ok(checkpoint);
    }
    let id = Id { name: BASELINE.to_owned(), revision: 1 };
    match store.save(id.clone(), Progress::default(), calibrate_baseline()?, None, Encoding::Full) {
        Ok((checkpoint, _)) => Ok(checkpoint),
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists => Ok(store.load(&id)?),
        Err(error) => Err(error.into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(args: &[&str]) -> Result<Option<Options>, Box<dyn Error>> {
        parse(args.iter().copied().map(OsString::from))
    }

    #[test]
    fn explicit_models_dir_preserves_the_previous_flag() {
        for flag in ["--models-dir", "--memory-dir"] {
            let opts = options(&["--mode", "clone", "--model", "test-model", flag, "my models"])
                .unwrap().unwrap();
            assert_eq!(opts.root, PathBuf::from("my models"));
        }
    }

    #[test]
    fn learning_rate_defaults_follow_the_arena_and_can_be_overridden() {
        for (arena, default) in [
            ("calibration", lif::LEARNING_RATE),
            ("hall", HALL_LEARNING_RATE),
            ("hall-moving", HALL_LEARNING_RATE),
        ] {
            let opts = options(&["--mode", "continue", "--model", "visor", "--arena", arena])
                .unwrap().unwrap();
            assert_eq!(opts.learning_rate, default);
            let opts = options(&[
                "--mode", "continue", "--model", "visor", "--learning-rate", "0.008",
                "--arena", arena,
            ]).unwrap().unwrap();
            assert_eq!(opts.learning_rate, 0.008);
        }
        for invalid in ["0", "-0.008", "inf", "NaN", "bad"] {
            let result = options(&["--mode", "continue", "--model", "visor", "--learning-rate", invalid]);
            assert!(matches!(result, Err(error) if error.to_string().contains("--learning-rate")));
        }
    }

    #[test]
    fn clone_and_continue_select_the_expected_baseline_and_checkpoint_format() {
        let opts = options(&[
            "--mode", "clone", "--from", "trained@2", "--model", "experiment",
            "--checkpoint", "delta", "--checkpoint-every", "0", "--episodes", "3",
        ]).unwrap().unwrap();
        assert_eq!(opts.mode, Mode::Clone(Source { name: "trained".to_owned(), revision: Some(2) }));
        assert_eq!(opts.format, Encoding::Delta);
        assert_eq!(opts.episodes, 3);
        assert_eq!(opts.checkpoint_every, 0);

        let opts = options(&["--mode", "continue", "--model", "experiment"]).unwrap().unwrap();
        assert_eq!(opts.mode, Mode::Continue);
        assert_eq!(opts.format, Encoding::Full);
        assert_eq!(opts.arena, TrainingArena::Calibration);
        let hall = options(&["--mode", "continue", "--model", "experiment", "--arena", "hall"])
            .unwrap().unwrap();
        assert_eq!(hall.arena, TrainingArena::Hall);
        let moving = options(&["--mode", "continue", "--model", "experiment", "--arena", "hall-moving"])
            .unwrap().unwrap();
        assert_eq!(moving.arena, TrainingArena::MovingHall);
        assert!(options(&["--mode", "continue", "--model", "experiment", "--from", "baseline"]).is_err());
        assert!(options(&["--mode", "clone", "--model", "baseline"]).is_err());
        assert!(options(&["--mode", "clone", "--model", "../baseline"]).is_err());
        assert!(options(&["--help"]).unwrap().is_none());
    }
}
