use super::{RASTER_CALIBRATION_ROOM, checkpoints::{self, BASELINE, Checkpoint, Encoding, Id, Progress, ResumeState, Store, TrainingArena}, interrupt::Interrupt, option_value, parse_value, unique_flag};
use mantis_lab::{
    evaluation::{self, EvalConfig}, hall, Arena, DepthLabel, SensorSettings, controller::SensorResolution, default_data_parent,
    lif::{self, Population}, lif_gpu::LifGpu, raster::{Scene, Shading},
};
use mantis_world::{MapSpawn, Vec3, WorldConfig};
use std::{collections::HashSet, error::Error, ffi::{OsStr, OsString}, fmt, io::{self, Write}, path::{Path, PathBuf}};

const SENSOR: SensorResolution = SensorResolution::High;
const POPULATION: Population = Population::Tiles128;
const TICKS: u32 = 48;
pub(super) const HALL_LEARNING_RATE: f32 = 0.016;
const SETTINGS: SensorSettings = SensorSettings { focal_pixels: SENSOR.focal_pixels(), range: lif::DEFAULT_DEPTH_RANGE as f64, background: 0 };
pub(super) const USAGE: &str = "\
Usage: mantis-wgpu learn --mode clone|continue|resume --model NAME [OPTIONS]

    --mode clone|continue|resume      Clone, continue with settings, or resume saved settings.
    --model NAME               Destination model. The name baseline is reserved.
    --from MODEL[@REVISION]    Clone source (default: baseline).
    --checkpoint full|delta    Save full or prefer sparse delta checkpoints (default: full).
    --arena calibration|hall|hall-moving
                               Select the original room, static hall, or moving-brush hall.
    --learning-rate RATE       Rate between 0 and 2 (exclusive). Defaults: 0.016 for halls, 0.08 for calibration.
    --probe-start N            Hall probe cursor (default: cumulative episodes).
    --episodes N               Episodes in this session (default: 10).
    --checkpoint-every N       Autosave after N episodes (default: 10, 0 disables autosave).
    --models-dir DIR           Override the portable models directory (alias: --memory-dir).
    -h, --help                 Show this help and exit.

All learning arenas use GPU rendering at 513x257 and 8192 LIF neurons. The hall uses one scripted probe per episode.
A completed session saves a final checkpoint. See documentation/CLI.md for examples.";

const EVAL_USAGE: &str = "\
Usage: mantis-wgpu eval --model NAME[@REVISION] [--arena hall|hall-moving] [--models-dir DIR]
Score frozen weights on the held-out hall (default: hall).
    --probe-step UNITS         Lateral movement in map units, 0.75 through 7.5 (default: 4).
    --control MODE             normal, no-motion, shuffled, or reversed-motion (default: normal).
Prints CSV to stdout and a summary to stderr.";

const MODELS_USAGE: &str = "Usage: mantis-wgpu models [--models-dir DIR] [--show NAME[@REVISION] | --revisions]
       mantis-wgpu models [--models-dir DIR] --export-full NAME[@REVISION] --export-to DIR
List saved models, inspect one checkpoint, or export a self-contained revision.";

pub(super) fn default_models_dir() -> io::Result<PathBuf> {
    Ok(default_data_parent()?.join("models"))
}

fn resolve_models_dir(root: Option<PathBuf>) -> io::Result<PathBuf> {
    match root {
        Some(root) => Ok(root),
        None => default_models_dir(),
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
    let mut revisions = false;
    let mut export = None;
    let mut target = None;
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
            Some("--revisions") => revisions = true,
            Some("--export-full") => export = Some(Source::parse(&option_text(&mut args, "--export-full")?)?),
            Some("--export-to") => target = Some(PathBuf::from(option_value(&mut args, "--export-to")?)),
            Some("--show") if show.is_none() => {
                let model = args.next().ok_or("--show needs a model name or revision")?;
                show = Some(Source::parse(model.to_str().ok_or("--show needs a UTF-8 name")?)?);
            }
            _ => return Err(format!("unexpected model option {arg:?}\n{MODELS_USAGE}").into()),
        }
    }
    let root = resolve_models_dir(root)?;
    match (export, target) {
        (Some(source), Some(target)) if !revisions && show.is_none() => {
            let store = Store::new(root, POPULATION.neurons() + 1);
            let destination = Store::new(target.clone(), POPULATION.neurons() + 1);
            let checkpoint = destination.export_full(load_source(&store, &source, false)?)?;
            println!("Exported {} as a full checkpoint to {}", checkpoint.id, target.display());
            return Ok(());
        }
        (None, None) => {}
        _ => return Err("export requires --export-full and --export-to without --show or --revisions".into()),
    }
    if revisions && show.is_some() {
        return Err("--show and --revisions are mutually exclusive".into());
    }
    if let Some(source) = show {
        let store = Store::new(root, POPULATION.neurons() + 1);
        let checkpoint = load_source(&store, &source, false)?;
        println!("{} ({})", checkpoint.id, checkpoint.encoding);
        println!("Episodes {}, weight updates {}", checkpoint.progress.episodes, checkpoint.progress.updates);
        println!("Weights FNV-1a/64 {:016x}", checkpoints::weights_fingerprint(&checkpoint.weights));
        if let Some(resume) = checkpoint.resume {
            println!("Resume {} at learning rate {}, next probe {:?}", resume.arena, resume.learning_rate, resume.next_probe);
        }
        match checkpoint.recipe {
            Some(recipe) => print!("{recipe}"),
            None => println!("Training recipe unavailable for this version 1 checkpoint."),
        }
        return Ok(());
    }
    let models = model_catalog(&root)?;
    let store = Store::new(root.clone(), POPULATION.neurons() + 1);
    println!("Models in {}", root.display());
    for model in models {
        if revisions {
            let ids = store.revisions(&model.id.name)?;
            if !ids.is_empty() {
                for id in ids {
                    let progress = store.load(&id).map(|checkpoint| checkpoint.progress);
                    println!("  {}", ModelSummary { id, progress });
                }
                continue;
            }
        }
        println!("  {model}");
    }
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
enum Mode {
    Clone(Source),
    Continue,
    Resume,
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
    let mut selected_arena = None;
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
            Some("--arena") => selected_arena = Some(match option_text(&mut args, flag)?.as_str() {
                "calibration" => TrainingArena::Calibration,
                "hall" => TrainingArena::Hall,
                "hall-moving" => TrainingArena::MovingHall,
                _ => return Err("--arena must be calibration, hall, or hall-moving".into()),
            }),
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
    let arena = selected_arena.unwrap_or(TrainingArena::Calibration);
    if mode.as_deref() != Some("resume") && probe_start.is_some() && arena == TrainingArena::Calibration {
        return Err("--probe-start applies to either hall arena".into());
    }
    let mode = match (mode.as_deref(), from) {
        (Some("clone"), from) => Mode::Clone(from.unwrap_or(Source { name: BASELINE.to_owned(), revision: None })),
        (Some("continue"), None) => Mode::Continue,
        (Some("continue"), Some(_)) => return Err("--from applies to clone mode only".into()),
        (Some("resume"), None) if selected_arena.is_none() && learning_rate.is_none() && probe_start.is_none() => Mode::Resume,
        (Some("resume"), _) => return Err("resume uses the saved arena, learning rate, and probe cursor; use continue to set new values".into()),
        _ => return Err("--mode must be clone, continue, or resume".into()),
    };
    let learning_rate = learning_rate.unwrap_or(match arena {
        TrainingArena::Calibration => lif::LEARNING_RATE,
        TrainingArena::Hall | TrainingArena::MovingHall => HALL_LEARNING_RATE,
    });
    let root = resolve_models_dir(root)?;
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
    mut options: Options, mut on_batch_end: impl FnMut() -> io::Result<BatchEnd>,
) -> Result<(), Box<dyn Error>> {
    let store = Store::new(options.root.clone(), POPULATION.neurons() + 1);
    let _model_lock = store.lock_model(&options.model)?;
    let mut saved = match (&options.mode, store.latest(&options.model)?) {
        (Mode::Clone(source), None) => load_source(&store, source, true)?,
        (Mode::Clone(_), Some(_)) => return Err(format!("model {} already exists; use continue or choose a new name", options.model).into()),
        (Mode::Continue | Mode::Resume, Some(id)) => store.load(&id)?,
        (Mode::Continue | Mode::Resume, None) => return Err(format!("model {} has no checkpoints; use clone to create it", options.model).into()),
    };
    if options.mode == Mode::Resume {
        let resume = saved.resume.ok_or("checkpoint has no exact resume state; use continue and select the training settings")?;
        options.arena = resume.arena;
        options.learning_rate = resume.learning_rate;
        options.probe_start = resume.next_probe;
    }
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
    let probe_count = match &world {
        TrainingWorld::Calibration(_) => None,
        TrainingWorld::Hall(hall) => Some(hall.len()),
    };
    if options.mode == Mode::Resume && options.probe_start.zip(probe_count).is_some_and(|(cursor, count)| cursor >= count) {
        return Err("saved probe cursor is outside the selected hall schedule".into());
    }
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
    let resume_at = |progress: Progress| ResumeState {
        arena: options.arena,
        learning_rate: options.learning_rate,
        next_probe: probe_count.map(|count| probe_at(probe_start, progress.episodes - starting_episodes, count)),
    };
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
                        let probe = probe_at(probe_start, offset, hall.len());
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
                    saved = save(&store, &options, &gpu, &saved, progress, &recipe, resume_at(progress))?;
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
                        saved = save(&store, &options, &gpu, &saved, progress, &recipe, resume_at(progress))?;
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
            match save(&store, &options, &gpu, &saved, progress, &recipe, resume_at(progress)) {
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

fn probe_at(start: u64, completed: u64, count: u64) -> u64 {
    (start % count + completed % count) % count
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
                Some("reversed-motion") => hall::Control::ReversedMotion,
                _ => return Err("--control must be normal, no-motion, shuffled, or reversed-motion".into()),
            },
            Some("--models-dir" | "--memory-dir") => {
                root = Some(PathBuf::from(args.next().ok_or("--models-dir needs a path")?));
            }
            _ => return Err(format!("unknown eval option {arg:?}\n{EVAL_USAGE}").into()),
        }
    }
    let source = source.ok_or("--model is required for eval")?;
    let store = Store::new(resolve_models_dir(root)?, POPULATION.neurons() + 1);
    let Checkpoint { id, weights, .. } = load_source(&store, &source, false)?;

    let report = evaluation::evaluate(&weights, EvalConfig { motion, probe_step, control })?;
    let moving = motion == hall::Motion::Moving;
    let brush_column = if moving { ",brush_x" } else { "" };
    let motion_column = if control == hall::Control::ReversedMotion { ",supplied_right" } else { "" };
    writeln!(output, "model,probe,spawn_x,spawn_z,achieved_right,reference_depth,predicted_depth,status{brush_column}{motion_column}")?;
    for (index, sample) in report.probes.iter().enumerate() {
        let depth = sample.prediction.depth.map(|depth| depth.to_string()).unwrap_or_default();
        write!(output, "{id},{index},{},{},{},{},{depth},{:?}",
            sample.spawn.x, sample.spawn.z, sample.right, sample.reference, sample.prediction.status)?;
        if moving {
            write!(output, ",{}", sample.brush_x)?;
        }
        if control == hall::Control::ReversedMotion {
            write!(output, ",{}", sample.supplied_right)?;
        }
        writeln!(output)?;
    }
    output.flush()?;
    let suite = if moving { "moving-brush hall" } else { "hall" };
    let metrics = report.overall;
    eprintln!("{id}: {}/{} estimates on the held-out {suite}", metrics.estimates, metrics.total);
    eprintln!("Probe step {probe_step}, control {control:?}, weights FNV-1a/64 {:016x}",
        checkpoints::weights_fingerprint(&weights));
    let adapter = report.adapter;
    eprintln!("Evaluation adapter: {} ({:?}, {}, {})", adapter.name, adapter.backend, adapter.driver, adapter.driver_info);
    if let (Some(mae), Some(constant), Some(median), Some(inverse)) =
        (metrics.mae, metrics.constant_answered_mae, metrics.median, metrics.inverse_mae)
    {
        eprintln!("MAE {mae:.2} map units, constant {constant:.2} on those same probes");
        eprintln!("Median absolute error {median:.2} map units, inverse-depth MAE {inverse:.5}");
    }
    if let (Some(fallback), Some(constant)) = (metrics.fallback_mae, metrics.constant_mae) {
        eprintln!("Fallback MAE {fallback:.2} over all probes, constant {constant:.2}, invalid readouts {}/{}",
            metrics.invalid_readouts, metrics.total);
    }
    for (label, stats) in ["below 28", "28 to below 80", "80 through 128", "above 128"].into_iter().zip(report.bands) {
        if let Some(fallback) = stats.fallback_mae {
            eprintln!("Depth {label}: {}/{} estimates, fallback MAE {fallback:.2}", stats.estimates, stats.total);
        }
    }
    Ok(())
}

fn save(
    store: &Store, options: &Options, gpu: &LifGpu, parent: &Checkpoint, progress: Progress, recipe: &str, resume: ResumeState,
) -> Result<Checkpoint, Box<dyn Error>> {
    let revision = if parent.id.name == options.model {
        parent.id.revision.checked_add(1).ok_or("checkpoint revision overflow")?
    } else {
        1
    };
    let id = Id { name: options.model.clone(), revision };
    let (checkpoint, encoding) = store.save_training(id, progress, gpu.read_weights()?, parent, options.format, recipe, resume)?;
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

pub(super) fn trial_checkpoint(root: Option<PathBuf>, source: &str) -> Result<Checkpoint, Box<dyn Error>> {
    let store = Store::new(resolve_models_dir(root)?, POPULATION.neurons() + 1);
    load_source(&store, &Source::parse(source)?, false)
}

fn load_source(store: &Store, source: &Source, pin_baseline: bool) -> Result<Checkpoint, Box<dyn Error>> {
    if let Some(checkpoint) = read_source(store, source)? {
        return Ok(checkpoint);
    }
    let id = Id { name: BASELINE.to_owned(), revision: 1 };
    let recipe = concat!("version=", env!("CARGO_PKG_VERSION"), "\n",
        "arena=synthetic-planar-fit\nprobe_order=calibration-fixed-v1\nadapter=CPU\n");
    let weights = calibrate_baseline()?;
    if !pin_baseline {
        return Ok(store.generated_baseline(weights, recipe)?);
    }
    match store.save(id.clone(), Progress::default(), weights, None, Encoding::Full, Some(recipe)) {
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
    fn resume_retains_the_next_probe_and_rejects_manual_overrides() {
        for count in [216, 1080] {
            assert_eq!(probe_at(100, 10, count), 110);
            assert_eq!(probe_at(count - 2, 5, count), 3);
        }
        let opts = options(&["--mode", "resume", "--model", "visor"]).unwrap().unwrap();
        assert_eq!(opts.mode, Mode::Resume);
        assert!(options(&["--mode", "resume", "--model", "visor", "--arena", "hall"]).is_err());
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
