use super::{RASTER_CALIBRATION_ROOM, checkpoints::{self, BASELINE, Checkpoint, Encoding, Id, Progress, Store}, hall, interrupt::Interrupt, option_value, parse_value, unique_flag};
use mantis_lab::{
    Arena, DepthLabel, SensorSettings, controller::SensorResolution, default_data_parent,
    lif::{self, Population}, lif_gpu::{DepthStatus, LifGpu}, raster::{Scene, Shading},
};
use mantis_world::{MapSpawn, Vec3, WorldConfig};
use std::{collections::HashSet, error::Error, ffi::{OsStr, OsString}, fmt, io::{self, Write}, path::{Path, PathBuf}};

const SENSOR: SensorResolution = SensorResolution::High;
const POPULATION: Population = Population::Tiles128;
const TICKS: u32 = 48;
pub(super) const HALL_LEARNING_RATE: f32 = 0.016;
const SETTINGS: SensorSettings = SensorSettings { focal_pixels: SENSOR.focal_pixels(), range: lif::DEFAULT_DEPTH_RANGE as f64, background: 0 };
pub(super) const USAGE: &str = "\
Usage: mantis-wgpu learn --mode clone|continue --model NAME [OPTIONS]

    --mode clone|continue      Start a new model or continue the latest saved revision.
    --model NAME               Destination model. The name baseline is reserved.
    --from MODEL[@REVISION]    Clone source (default: baseline).
    --checkpoint full|delta    Save full or prefer sparse delta checkpoints (default: full).
    --arena calibration|hall|hall-moving
                               Select the original room, static hall, or moving-brush hall.
    --learning-rate RATE       Rate between 0 and 2 (exclusive). Defaults: 0.016 for halls, 0.08 for calibration.
    --probe-start N            Hall probe cursor (default: cumulative episodes).
    --episodes N               Episodes in this session (default: 10).
    --checkpoint-every N       Autosave after N episodes (default: 10, 0 disables autosave).
    --models-dir DIR           Override the sibling models directory (alias: --memory-dir).
    -h, --help                 Show this help and exit.

All learning arenas use GPU rendering at 513x257 and 8192 LIF neurons. The hall uses one scripted probe per episode.
A completed session saves a final checkpoint. See documentation/CLI.md for examples.";

const EVAL_USAGE: &str = "\
Usage: mantis-wgpu eval --model NAME[@REVISION] [--arena hall|hall-moving] [--models-dir DIR]
Score frozen weights on the held-out hall (default: hall).
    --probe-step UNITS         Lateral movement in map units, 0.75 through 7.5 (default: 4).
    --control MODE             normal, no-motion, or shuffled (default: normal).
Prints CSV to stdout and a summary to stderr.";

const MODELS_USAGE: &str = "Usage: mantis-wgpu models [--models-dir DIR] [--show NAME[@REVISION]]
List saved models and their latest revisions, or show one checkpoint's provenance.";

pub(super) fn default_models_dir() -> PathBuf {
    models_dir(&default_data_parent())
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
    let mut root = None;
    let mut show = None;
    let mut seen = HashSet::new();
    while let Some(arg) = args.next() {
        unique_flag(&mut seen, &arg)?;
        match arg.to_str() {
            Some("-h" | "--help") => {
                println!("{MODELS_USAGE}");
                return Ok(());
            }
            Some("--models-dir" | "--memory-dir") if root.is_none() => {
                root = Some(PathBuf::from(args.next().ok_or("--models-dir needs a path")?));
            }
            Some("--show") if show.is_none() => {
                let model = args.next().ok_or("--show needs a model name or revision")?;
                show = Some(Source::parse(model.to_str().ok_or("--show needs a UTF-8 name")?)?);
            }
            _ => return Err(format!("unexpected model option {arg:?}\n{MODELS_USAGE}").into()),
        }
    }
    let root = root.unwrap_or_else(default_models_dir);
    if let Some(source) = show {
        let store = Store::new(root, POPULATION.neurons() + 1);
        let checkpoint = load_source(&store, &source)?;
        println!("{} ({})", checkpoint.id, checkpoint.encoding);
        println!("Episodes {}, weight updates {}", checkpoint.progress.episodes, checkpoint.progress.updates);
        println!("Weights FNV-1a/64 {:016x}", checkpoints::weights_fingerprint(&checkpoint.weights));
        match checkpoint.recipe {
            Some(recipe) => print!("{recipe}"),
            None => println!("Training recipe unavailable for this version 1 checkpoint."),
        }
        return Ok(());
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
    probe_start: Option<u64>,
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
    let mut probe_start = None;
    let mut checkpoint_every = 10;
    let mut root = None;
    let mut seen = HashSet::new();
    while let Some(arg) = args.next() {
        unique_flag(&mut seen, &arg)?;
        let flag = arg.to_str().unwrap_or_default();
        match arg.to_str() {
            Some("-h" | "--help") => return Ok(None),
            Some("--mode") => mode = Some(option_text(&mut args, flag)?),
            Some("--model") => model = Some(option_text(&mut args, flag)?),
            Some("--from") => from = Some(Source::parse(&option_text(&mut args, flag)?)?),
            Some("--checkpoint") => format = option_text(&mut args, flag)?.parse()?,
            Some("--arena") => arena = match option_text(&mut args, flag)?.as_str() {
                "calibration" => TrainingArena::Calibration,
                "hall" => TrainingArena::Hall,
                "hall-moving" => TrainingArena::MovingHall,
                _ => return Err("--arena must be calibration, hall, or hall-moving".into()),
            },
            Some("--learning-rate") => {
                let rate: f32 = option_text(&mut args, flag)?.parse()
                    .map_err(|_| "--learning-rate must be a finite number between 0 and 2, exclusive")?;
                if !lif::valid_learning_rate(rate) {
                    return Err("--learning-rate must be a finite number between 0 and 2, exclusive".into());
                }
                learning_rate = Some(rate);
            }
            Some("--probe-start") => probe_start = Some(parse_value(&option_value(&mut args, flag)?, flag, "a nonnegative integer")?),
            Some("--episodes") => episodes = episode_count(&option_value(&mut args, flag)?)?,
            Some("--checkpoint-every") => checkpoint_every = checkpoint_interval(&option_value(&mut args, flag)?)?,
            Some("--models-dir" | "--memory-dir") => root = Some(args.next().ok_or("--models-dir needs a path")?.into()),
            _ => return Err(format!("unknown learning option {:?}\n{USAGE}", arg).into()),
        }
    }
    let model = model.ok_or("--model is required")?;
    checkpoints::validate_name(&model)?;
    if model == BASELINE {
        return Err("baseline is reserved for the built-in starting model".into());
    }
    if probe_start.is_some() && arena == TrainingArena::Calibration {
        return Err("--probe-start applies to either hall arena".into());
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
    Ok(Some(Options { mode, model, format, arena, learning_rate, episodes, probe_start, checkpoint_every, root }))
}

fn option_text(args: &mut impl Iterator<Item = OsString>, flag: &str) -> io::Result<String> {
    option_value(args, flag)?.into_string().map_err(|_| {
        io::Error::new(io::ErrorKind::InvalidInput, format!("{flag} needs a UTF-8 value"))
    })
}

pub(super) fn episode_count(value: &OsStr) -> io::Result<u64> {
    let episodes = parse_value(value, "--episodes", "a positive integer")?;
    if episodes == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--episodes must be positive"));
    }
    Ok(episodes)
}

pub(super) fn checkpoint_interval(value: &OsStr) -> io::Result<u64> {
    parse_value(value, "--checkpoint-every", "a nonnegative integer")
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
    let _model_lock = store.lock_model(&options.model)?;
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
    if options.learning_rate > 1.0 {
        eprintln!("Learning rates above 1 may oscillate on repeated probes.");
    }
    println!("Checkpoints in {}", options.root.display());

    let interrupt = Interrupt::install()?;
    let starting_updates = progress.updates;
    let starting_episodes = progress.episodes;
    let probe_start = options.probe_start.unwrap_or(starting_episodes);
    let order = match options.arena {
        TrainingArena::Calibration => "calibration-48-ticks",
        TrainingArena::Hall => "hall-fixed-v1",
        TrainingArena::MovingHall => "moving-hall-fixed-v1",
    };
    let recipe = format!(
        "version={}\narena={}\nsource={}\nsource_weights_fnv1a64={:016x}\nsource_episodes={}\nlearning_rate={}\n\
         probe_order={order}\nprobe_start={probe_start}\nepisodes_per_batch={}\ncheckpoint_every={}\n\
         requested_encoding={}\nadapter={:?}\n",
        env!("CARGO_PKG_VERSION"), options.arena, saved.id, checkpoints::weights_fingerprint(&saved.weights),
        starting_episodes, options.learning_rate, options.episodes, options.checkpoint_every, options.format,
        gpu.adapter_info(),
    );
    let mut since_save = 0;
    let session: Result<(), Box<dyn Error>> = (|| {
        loop {
            for _ in 0..options.episodes {
                if interrupt.requested() {
                    break;
                }
                let next_episode = progress.episodes.checked_add(1).ok_or("training episode count overflow")?;
                let updates = match &world {
                    TrainingWorld::Calibration(arena) => calibration_episode(arena, &mut gpu, options.learning_rate)?,
                    TrainingWorld::Hall(hall) => {
                        let offset = progress.episodes - starting_episodes;
                        let probe = (probe_start % hall.len() + offset % hall.len()) % hall.len();
                        let sample = hall.observe(SETTINGS, &mut gpu, probe)?;
                        let updated = gpu.apply_feedback_with_rate(
                            sample.prediction.packet.from_tick, sample.reference as f32, options.learning_rate,
                        )?;
                        updated as u64
                    }
                };
                progress.updates = progress.updates.checked_add(updates).ok_or("training update count overflow")?;
                progress.episodes = next_episode;
                since_save += 1;
                if options.checkpoint_every != 0 && since_save == options.checkpoint_every {
                    saved = save(&store, &options, &gpu, &saved, progress, &recipe)?;
                    since_save = 0;
                }
            }
            println!("Completed {} total episodes and {} weight updates.", progress.episodes, progress.updates);
            let batch_end = if interrupt.requested() { BatchEnd::SaveAndStop } else { on_batch_end()? };
            if interrupt.requested() {
                eprintln!("Interrupted. Finishing the current checkpoint.");
            }
            match (batch_end, interrupt.requested()) {
                (BatchEnd::KeepTraining, false) => {}
                (decision, interrupted) => {
                    if since_save != 0 {
                        saved = save(&store, &options, &gpu, &saved, progress, &recipe)?;
                        since_save = 0;
                    }
                    if interrupted || matches!(decision, BatchEnd::SaveAndStop) {
                        return Ok(());
                    }
                }
            }
        }
    })();
    if session.is_err() {
        let incomplete_updates = gpu.training_updates() != progress.updates - starting_updates;
        if incomplete_updates {
            eprintln!("The unfinished episode changed the weights. Recovery would include a partial episode.");
        } else if since_save != 0 {
            match save(&store, &options, &gpu, &saved, progress, &recipe) {
                Ok(checkpoint) => {
                    eprintln!("Recovered {since_save} completed unsaved episodes in {}.", checkpoint.id);
                    return session;
                }
                Err(error) => eprintln!("Could not save a recovery checkpoint: {error}"),
            }
        }
        if since_save != 0 || incomplete_updates {
            eprintln!("{since_save} completed episodes were not saved. Last checkpoint: {}.", saved.id);
        }
    }
    session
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

pub(super) fn evaluate(args: impl Iterator<Item = OsString>) -> Result<(), Box<dyn Error>> {
    evaluate_to(args, io::BufWriter::new(io::stdout().lock()))
}

pub(super) fn evaluate_to(
    mut args: impl Iterator<Item = OsString>, mut output: impl Write,
) -> Result<(), Box<dyn Error>> {
    let mut source = None;
    let mut root = None;
    let mut motion = hall::Motion::Static;
    let mut probe_step: f64 = 4.0;
    let mut control = hall::Control::Normal;
    let mut seen = HashSet::new();
    while let Some(arg) = args.next() {
        unique_flag(&mut seen, &arg)?;
        match arg.to_str() {
            Some("--help" | "-h") => {
                writeln!(output, "{EVAL_USAGE}")?;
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
            Some("--probe-step") => {
                let invalid = "--probe-step must be a number from 0.75 through 7.5";
                let value = args.next().ok_or(invalid)?;
                probe_step = value.to_str().ok_or(invalid)?.parse().map_err(|_| invalid)?;
                if !(0.75..=7.5).contains(&probe_step) {
                    return Err(invalid.into());
                }
            }
            Some("--control") => control = match args.next().as_deref().and_then(|arg| arg.to_str()) {
                Some("normal") => hall::Control::Normal,
                Some("no-motion") => hall::Control::NoMotion,
                Some("shuffled") => hall::Control::Shuffled,
                _ => return Err("--control must be normal, no-motion, or shuffled".into()),
            },
            Some("--models-dir" | "--memory-dir") => {
                root = Some(PathBuf::from(args.next().ok_or("--models-dir needs a path")?));
            }
            _ => return Err(format!("unknown eval option {arg:?}\n{EVAL_USAGE}").into()),
        }
    }
    let source = source.ok_or("--model is required for eval")?;
    let store = Store::new(root.unwrap_or_else(default_models_dir), POPULATION.neurons() + 1);
    let Checkpoint { id, weights, .. } = load_source(&store, &source)?;

    let mut config = world_config();
    config.walk_speed = probe_step * f64::from(config.tick_hz);
    let hall = hall::Hall::prepare(hall::Split::HeldOut, motion, config)?;
    let mut gpu = connect_raster(hall.scene()?, Shading::BakedLight, &weights)?;
    let moving = motion == hall::Motion::Moving;
    let brush_column = if moving { ",brush_x" } else { "" };
    writeln!(output, "model,probe,spawn_x,spawn_z,achieved_right,reference_depth,predicted_depth,status{brush_column}")?;
    let mut statistics = EvalStats::default();
    let mut groups: [EvalStats; 4] = Default::default();
    for index in 0..hall.len() {
        let sample = hall.observe_controlled(SETTINGS, &mut gpu, index, control)?;
        let group = match sample.reference {
            depth if depth < 28.0 - 1e-8 => 0,
            depth if depth < 80.0 - 1e-8 => 1,
            depth if depth <= 128.0 + 1e-8 => 2,
            _ => 3,
        };
        statistics.record(sample.reference, sample.prediction.depth, sample.prediction.status);
        groups[group].record(sample.reference, sample.prediction.depth, sample.prediction.status);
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
    eprintln!("{id}: {}/{} estimates on the held-out {suite}", statistics.errors.len(), statistics.total);
    let adapter = gpu.adapter_info();
    eprintln!("Probe step {probe_step}, control {control:?}, weights FNV-1a/64 {:016x}",
        checkpoints::weights_fingerprint(&weights));
    eprintln!("Evaluation adapter: {} ({:?}, {}, {})", adapter.name, adapter.backend, adapter.driver, adapter.driver_info);
    statistics.report();
    for (label, stats) in ["below 28", "28 to below 80", "80 through 128", "above 128"].into_iter().zip(groups) {
        if stats.total > 0 {
            eprintln!("Depth {label}: {}/{} estimates, fallback MAE {:.2}",
                stats.errors.len(), stats.total, stats.fallback_error / stats.total as f64);
        }
    }
    Ok(())
}

#[derive(Default)]
struct EvalStats {
    total: usize,
    errors: Vec<f64>,
    inverse_error: f64,
    constant_answered: f64,
    constant_all: f64,
    fallback_error: f64,
    invalid_readouts: usize,
}

impl EvalStats {
    fn record(&mut self, reference: f64, estimate: Option<f32>, status: DepthStatus) {
        // The median depth in the scripted training hall.
        const CONSTANT_DEPTH: f64 = 64.0;
        let constant = (CONSTANT_DEPTH - reference).abs();
        self.total += 1;
        self.constant_all += constant;
        self.invalid_readouts += (status == DepthStatus::InvalidReadout) as usize;
        if let Some(estimate) = estimate.map(f64::from) {
            let error = (estimate - reference).abs();
            self.errors.push(error);
            self.inverse_error += (f64::from(lif::REFERENCE_DEPTH) / estimate
                - f64::from(lif::REFERENCE_DEPTH) / reference).abs();
            self.constant_answered += constant;
            self.fallback_error += error;
        } else {
            self.fallback_error += constant;
        }
    }

    fn report(mut self) {
        let count = self.errors.len();
        if count > 0 {
            let mae = self.errors.iter().sum::<f64>() / count as f64;
            self.errors.sort_unstable_by(f64::total_cmp);
            let median = (self.errors[(count - 1) / 2] + self.errors[count / 2]) / 2.0;
            eprintln!("MAE {mae:.2} map units, constant {:.2} on those same probes",
                self.constant_answered / count as f64);
            eprintln!("Median absolute error {median:.2} map units, inverse-depth MAE {:.5}",
                self.inverse_error / count as f64);
        }
        if self.total > 0 {
            eprintln!("Fallback MAE {:.2} over all probes, constant {:.2}, invalid readouts {}/{}",
                self.fallback_error / self.total as f64, self.constant_all / self.total as f64,
                self.invalid_readouts, self.total);
        }
    }
}

fn save(
    store: &Store, options: &Options, gpu: &LifGpu, parent: &Checkpoint, progress: Progress, recipe: &str,
) -> Result<Checkpoint, Box<dyn Error>> {
    let revision = if parent.id.name == options.model {
        parent.id.revision.checked_add(1).ok_or("checkpoint revision overflow")?
    } else {
        1
    };
    let id = Id { name: options.model.clone(), revision };
    let (checkpoint, encoding) = store.save(id, progress, gpu.read_weights()?, Some(parent), options.format, Some(recipe))?;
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
    let recipe = concat!("version=", env!("CARGO_PKG_VERSION"), "\n",
        "arena=synthetic-planar-fit\nprobe_order=calibration-fixed-v1\nadapter=CPU\n");
    match store.save(id.clone(), Progress::default(), calibrate_baseline()?, None, Encoding::Full, Some(recipe)) {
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
    fn evaluation_accounts_for_abstentions_and_keeps_a_matched_constant() {
        let mut stats = EvalStats::default();
        stats.record(48.0, Some(52.0), DepthStatus::Estimate);
        stats.record(128.0, None, DepthStatus::InvalidReadout);
        assert_eq!(stats.errors, vec![4.0]);
        assert_eq!(stats.total, 2);
        assert_eq!(stats.invalid_readouts, 1);
        assert_eq!(stats.constant_answered, 16.0);
        assert_eq!(stats.constant_all, 80.0);
        assert_eq!(stats.fallback_error, 68.0);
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
        for invalid in ["0", "-0.008", "2", "10", "inf", "NaN", "bad"] {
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
