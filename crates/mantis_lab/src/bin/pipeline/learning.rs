use super::{RASTER_CALIBRATION_ROOM, checkpoints::{self, BASELINE, Checkpoint, Encoding, Id, Progress, Store}};
use mantis_lab::{
    Arena, DepthLabel, SensorSettings, controller::SensorResolution, default_results_dir,
    lif::{self, Population}, lif_gpu::LifGpu, raster::{Scene, Shading},
};
use mantis_world::{MapSpawn, Vec3, WorldConfig};
use std::{error::Error, ffi::OsString, fmt, io, path::{Path, PathBuf}};

const SENSOR: SensorResolution = SensorResolution::High;
const POPULATION: Population = Population::Tiles128;
const TICKS: u32 = 48;
pub(super) const USAGE: &str = "\
Usage: mantis-wgpu learn --mode clone|continue --model NAME [OPTIONS]

    --mode clone|continue      Start a new model or continue the latest saved revision.
    --model NAME               Destination model. The name baseline is reserved.
    --from MODEL[@REVISION]    Clone source (default: baseline).
    --checkpoint full|delta    Save full or prefer sparse delta checkpoints (default: full).
    --episodes N               Episodes in this session (default: 10, 48 ticks each).
    --checkpoint-every N       Autosave after N episodes (default: 10, 0 disables autosave).
    --models-dir DIR           Override the sibling models directory (alias: --memory-dir).
    -h, --help                 Show this help and exit.

Learning uses depth feedback in the bundled GPU calibration room at 513x257 and 8192 neurons.
A completed session saves a final checkpoint. See documentation/CLI.md for examples.";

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

pub(super) struct Options {
    mode: Mode,
    model: String,
    format: Encoding,
    episodes: u64,
    checkpoint_every: u64,
    root: PathBuf,
}

pub(super) fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>, Box<dyn Error>> {
    let mut mode = None;
    let mut model = None;
    let mut from = None;
    let mut format = Encoding::Full;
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
    let root = root.unwrap_or_else(default_models_dir);
    Ok(Some(Options { mode, model, format, episodes, checkpoint_every, root }))
}

pub(super) enum BatchEnd {
    KeepTraining,
    SaveAndContinue,
    SaveAndStop,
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
    let config = WorldConfig { walk_speed: 120.0, ..WorldConfig::default() };
    let arena = Arena::prepare(RASTER_CALIBRATION_ROOM, config)?;
    let spawn = arena.map_info().player_start.unwrap_or(MapSpawn {
        position: Vec3::new(0.0, 24.03125, 0.0), yaw: 0.0,
    });
    let settings = SensorSettings { focal_pixels: SENSOR.focal_pixels(), range: 384.0, background: 0 };
    let observer = arena.observer(settings, |_| 0)?;
    let mut evaluator = arena.evaluator();
    let mut gpu = LifGpu::connect_population(&saved.weights, SENSOR, POPULATION)?;
    let scene = Scene::from_bsp29(arena.source_bytes(), None)?;
    gpu.attach_raster(scene, settings.range as f32, settings.background, Shading::Calibration, true)?;
    println!("Training {} from {} ({})", options.model, saved.id, gpu.adapter_info().name);
    println!("Checkpoints in {}", options.root.display());

    let mut since_save = 0;
    loop {
        for _ in 0..options.episodes {
            let mut state = arena.world().spawn(spawn.position, spawn.yaw)?;
            let mut motion = None;
            gpu.reset();
            for _ in 0..TICKS {
                let prediction = gpu.exchange_raster(state.tick(), motion.as_ref(), observer.camera(&state)?)?;
                if let DepthLabel::Surface { axial_map_units } = evaluator.center_depth(&state, settings.range)? {
                    if gpu.apply_feedback(state.tick(), axial_map_units as f32)? {
                        progress.updates = progress.updates.checked_add(1).ok_or("training update count overflow")?;
                    }
                }
                let transition = arena.world().step(&state, prediction.packet.intent.action())?;
                motion = Some(transition.motion);
                state = transition.next;
            }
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

fn load_source(store: &Store, source: &Source) -> Result<Checkpoint, Box<dyn Error>> {
    let id = match source.revision {
        Some(revision) => Some(Id { name: source.name.clone(), revision }),
        None => store.latest(&source.name)?,
    };
    if let Some(id) = id {
        match store.load(&id) {
            Ok(checkpoint) => return Ok(checkpoint),
            Err(error) if error.kind() == io::ErrorKind::NotFound && id.name == BASELINE && id.revision == 1 => {}
            Err(error) => return Err(error.into()),
        }
    }
    if source.name != BASELINE {
        return Err(format!("model {} has no checkpoints", source.name).into());
    }
    let model = lif::calibrate_population(SENSOR, POPULATION).ok_or("incompatible built-in baseline")?;
    let id = Id { name: BASELINE.to_owned(), revision: 1 };
    match store.save(id.clone(), Progress::default(), model.weights, None, Encoding::Full) {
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
        assert!(options(&["--mode", "continue", "--model", "experiment", "--from", "baseline"]).is_err());
        assert!(options(&["--mode", "clone", "--model", "baseline"]).is_err());
        assert!(options(&["--mode", "clone", "--model", "../baseline"]).is_err());
        assert!(options(&["--help"]).unwrap().is_none());
    }
}
