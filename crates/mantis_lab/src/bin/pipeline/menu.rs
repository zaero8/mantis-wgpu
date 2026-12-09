use super::{checkpoints::BASELINE, learning::{self, BatchEnd, ModelSummary}, parse_args, parse_ticks, spawn_component, Options, USAGE};
use std::{
    error::Error,
    ffi::{OsStr, OsString},
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};

const CHOICES: &str = "\
1  Run GPU baseline
2  Run CPU reference with baseline settings
3  Run scripted corridor
4  Configure a custom run
5  Learning
6  List saved models
7  Evaluate a model
h  Show help
q  Quit";

enum Selection {
    Trial { name: &'static str, options: Options },
    Learn(learning::Options),
    Evaluate(Vec<OsString>),
}

pub(super) fn run(models_dir: PathBuf) -> Result<(), Box<dyn Error>> {
    println!("Mantis {}", env!("CARGO_PKG_VERSION"));
    let input = io::stdin();
    let output = io::stdout();
    loop {
        let selection = select(&mut input.lock(), &mut output.lock(), &models_dir)?;
        let Some(selection) = selection else {
            return Ok(());
        };
        let result = match selection {
            Selection::Trial { name, mut options } => (|| {
                options.out = super::fresh_output(&options.out, name)?;
                options.reserve_output = false;
                println!("Output directory {}", options.out.display());
                super::run(options)
            })(),
            Selection::Learn(options) => learning::run(options, || {
                learning_batch_end(&mut input.lock(), &mut output.lock())
            }),
            Selection::Evaluate(args) => (|| {
                let directory = super::fresh_output(&super::default_results_dir()?, "evaluation")?;
                let path = directory.join("evaluation.csv");
                learning::evaluate_to(args.into_iter(), io::BufWriter::new(fs::File::create(&path)?))?;
                fs::File::create_new(directory.join("complete"))?;
                println!("Evaluation CSV saved to {}", path.display());
                Ok(())
            })(),
        };
        if let Err(error) = result {
            eprintln!("Run failed: {error}");
        }
    }
}

fn select(
    input: &mut impl BufRead, output: &mut impl Write, models_dir: &Path,
) -> io::Result<Option<Selection>> {
    loop {
        writeln!(output, "\n{CHOICES}")?;
        let Some(choice) = prompt(input, output, "Select", "1")? else {
            return Ok(None);
        };
        let (name, args) = match choice.to_ascii_lowercase().as_str() {
            "1" => ("baseline", Vec::new()),
            "2" => ("cpu-reference", os_args(&["--renderer", "cpu"])),
            "3" => ("scripted", os_args(&["--controller", "scripted"])),
            "4" => match custom_args(input, output) {
                Ok(args) => ("custom", args),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(error) => return Err(error),
            },
            "5" => {
                let args = match learning_args(input, output, models_dir) {
                    Ok(args) => args,
                    Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                    Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                    Err(error) => {
                        writeln!(output, "Learning setup failed: {error}")?;
                        continue;
                    }
                };
                match learning::parse(args.into_iter()) {
                    Ok(Some(options)) => return Ok(Some(Selection::Learn(options))),
                    Ok(None) => writeln!(output, "{}", learning::USAGE)?,
                    Err(error) => writeln!(output, "Invalid learning settings: {error}")?,
                }
                continue;
            }
            "6" => {
                match learning::model_catalog(models_dir) {
                    Ok(models) => {
                        writeln!(output, "Models in {}", models_dir.display())?;
                        for model in models {
                            writeln!(output, "  {model}")?;
                        }
                    }
                    Err(error) => writeln!(output, "Model listing failed: {error}")?,
                }
                continue;
            }
            "7" => match evaluation_args(input, output, models_dir) {
                Ok(args) => return Ok(Some(Selection::Evaluate(args))),
                Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(error) => {
                    writeln!(output, "Evaluation setup failed: {error}")?;
                    continue;
                }
            },
            "h" | "help" => {
                writeln!(output, "{USAGE}")?;
                continue;
            }
            "q" | "quit" => return Ok(None),
            _ => {
                writeln!(output, "Choose 1 through 7, h, or q.")?;
                continue;
            }
        };
        match parse_args(args.into_iter()) {
            Ok(Some(options)) => return Ok(Some(Selection::Trial { name, options })),
            Ok(None) => writeln!(output, "{USAGE}")?,
            Err(error) => writeln!(output, "Invalid run settings: {error}")?,
        }
    }
}

fn learning_args(
    input: &mut impl BufRead, output: &mut impl Write, models_dir: &Path,
) -> io::Result<Vec<OsString>> {
    writeln!(output, "1. Choose the starting model. Type :back to return to the menu.")?;
    let mode = choose(input, output, "Start from", &["clone", "continue", "resume"])?;
    let mut args = os_args(&["--mode", &mode, "--models-dir"]);
    args.push(models_dir.as_os_str().to_owned());
    let models = learning::model_catalog(models_dir)?;
    writeln!(output, "Models in {}", models_dir.display())?;
    let model = if mode == "clone" {
        let source = choose_model(input, output, &models, ModelAction::Clone)?;
        args.extend(os_args(&["--from", &source]));
        loop {
            let model = input_line(input, output, "New model name", "")?;
            if model == BASELINE || models.iter().any(|saved| saved.id.name == model) {
                writeln!(output, "That model name is already in use.")?;
            } else if super::checkpoints::validate_name(&model).is_ok() {
                break model;
            } else {
                writeln!(output, "Use 1–48 lowercase letters, digits, hyphens or underscores.")?;
            }
        }
    } else {
        choose_model(input, output, &models, ModelAction::Continue)?
    };

    writeln!(output, "2. Configure training and checkpoints.")?;
    let arena = if mode == "resume" {
        None
    } else {
        Some(choose(input, output, "Arena", &["calibration", "hall", "hall-moving"])?)
    };
    let format = choose(input, output, "Checkpoint format", &["full", "delta"])?;
    if let Some(arena) = arena {
        let default_rate = if arena == "calibration" { super::lif::LEARNING_RATE } else { learning::HALL_LEARNING_RATE };
        let rate = loop {
            let value = input_line(input, output, "Learning rate", &default_rate.to_string())?;
            if value.parse::<f32>().is_ok_and(super::lif::valid_learning_rate) {
                break value;
            }
            writeln!(output, "Enter a finite learning rate strictly between 0 and 2.")?;
        };
        args.extend(os_args(&["--arena", &arena, "--learning-rate", &rate]));
    }
    loop {
        let episodes = input_line(input, output, "Episodes before the next prompt", "10")?;
        let autosave = input_line(input, output, "Autosave every N episodes (0 disables)", "10")?;
        if learning::episode_count(OsStr::new(&episodes)).is_ok() && learning::checkpoint_interval(OsStr::new(&autosave)).is_ok() {
            args.extend(os_args(&[
                "--model", &model, "--checkpoint", &format,
                "--episodes", &episodes, "--checkpoint-every", &autosave,
            ]));
            return Ok(args);
        }
        writeln!(output, "Enter a positive episode count and a nonnegative autosave interval.")?;
    }
}

fn evaluation_args(
    input: &mut impl BufRead, output: &mut impl Write, models_dir: &Path,
) -> io::Result<Vec<OsString>> {
    let models = learning::model_catalog(models_dir)?;
    let model = choose_model(input, output, &models, ModelAction::Evaluate)?;
    let arena = choose(input, output, "Arena", &["hall", "hall-moving"])?;
    let step = loop {
        let value = input_line(input, output, "Lateral probe step", "4")?;
        if value.parse::<f64>().is_ok_and(|step| (0.75..=7.5).contains(&step)) {
            break value;
        }
        writeln!(output, "Enter a step from 0.75 through 7.5 map units.")?;
    };
    let control = choose(input, output, "Control", &["normal", "no-motion", "shuffled", "reversed-motion"])?;
    let mut args = os_args(&["--model", &model, "--arena", &arena, "--probe-step", &step,
        "--control", &control, "--models-dir"]);
    args.push(models_dir.as_os_str().to_owned());
    Ok(args)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ModelAction {
    Clone,
    Continue,
    Evaluate,
}

fn choose_model(
    input: &mut impl BufRead, output: &mut impl Write, models: &[ModelSummary], action: ModelAction,
) -> io::Result<String> {
    let can_pin = action != ModelAction::Continue;
    let mut available = Vec::new();
    for model in models.iter().filter(|model| can_pin || model.id.name != BASELINE) {
        if model.progress.is_ok() {
            available.push(model);
            writeln!(output, "  {}  {model}", available.len())?;
        } else {
            writeln!(output, "     {model}")?;
        }
    }
    if available.is_empty() && !can_pin {
        writeln!(output, "No saved models are available to continue. Use clone to start a model.")?;
        return Err(io::ErrorKind::Interrupted.into());
    }
    let label = match action {
        ModelAction::Clone => "Clone source (number, name, or name@revision)",
        ModelAction::Continue => "Model to continue (number or name)",
        ModelAction::Evaluate => "Model to evaluate (number, name, or name@revision)",
    };
    let default = if can_pin && !available.is_empty() { "1" } else { "" };
    loop {
        let value = input_line(input, output, label, default)?;
        let by_number = value.parse::<usize>().ok().and_then(|number| number.checked_sub(1))
            .and_then(|index| available.get(index).copied());
        let selected = by_number.or_else(|| available.iter().copied().find(|model| model.id.name == value));
        if let Some(model) = selected {
            return Ok(if can_pin { model.id.to_string() } else { model.id.name.clone() });
        }
        if can_pin && value.contains('@') {
            return Ok(value);
        }
        writeln!(output, "Choose an available model, or type :back.")?;
    }
}

fn learning_batch_end(input: &mut impl BufRead, output: &mut impl Write) -> io::Result<BatchEnd> {
    loop {
        writeln!(output, "c  Train another batch
s  Save and train another batch
q  Save and return to the menu")?;
        let action = prompt(input, output, "Select", "q")?;
        match action.as_deref() {
            Some("c") => return Ok(BatchEnd::KeepTraining),
            Some("s") => return Ok(BatchEnd::SaveAndContinue),
            Some("q" | ":back") | None => return Ok(BatchEnd::SaveAndStop),
            _ => writeln!(output, "Choose c, s, or q.")?,
        }
    }
}

fn custom_args(input: &mut impl BufRead, output: &mut impl Write) -> io::Result<Vec<OsString>> {
    writeln!(output, "Press Enter to accept a default. Type :back to return to the menu.")?;
    let controller = choose(input, output, "Controller", &["lif", "scripted"])?;
    let lif = controller == "lif";
    let renderer = if lif {
        choose(input, output, "Renderer", &["gpu", "cpu"])?
    } else {
        "cpu".to_owned()
    };
    let mut args = os_args(&["--controller", &controller, "--renderer", &renderer]);
    let sensor_choices = if lif {
        ["513x257", "129x65", "65x33"]
    } else {
        ["65x33", "129x65", "513x257"]
    };
    let sensor = choose(input, output, "Sensor", &sensor_choices)?;
    args.extend(os_args(&["--sensor", &sensor]));
    if lif {
        let mut counts = vec!["8192", "1536", "768", "384"];
        if sensor == "513x257" {
            counts.push("128k");
        }
        let neurons = choose(input, output, "LIF neurons", &counts)?;
        args.extend(os_args(&["--neurons", &neurons]));
    }

    let room = if lif { "calibration room" } else { "scripted corridor" };
    let map = input_line(input, output, &format!("BSP29 map path (Enter for the {room})"), "")?;
    if !map.is_empty() {
        args.extend(os_args(&["--map", &map]));
        if yes(input, output, "Omit inline brush models from rendering and collision")? {
            args.push("--world-only".into());
        }
        if renderer == "gpu" {
            let palette = input_line(input, output, "Palette path (optional)", "")?;
            if !palette.is_empty() {
                args.extend(os_args(&["--palette", &palette]));
            }
        }
        loop {
            let spawn = input_line(input, output, "Spawn X Y Z YAW_DEG (optional)", "")?;
            if spawn.is_empty() {
                break;
            }
            let coords: Vec<&str> = spawn.split_whitespace().collect();
            if coords.len() == 4 && coords.iter().all(|v| spawn_component(OsStr::new(*v)).is_ok()) {
                args.push("--spawn".into());
                args.extend(coords.into_iter().map(OsString::from));
                break;
            }
            writeln!(output, "Enter four finite numbers separated by spaces.")?;
        }
    } else if lif && yes(input, output, "Enable online LIF feedback")? {
        args.push("--lif-feedback".into());
    }
    if renderer == "gpu" && yes(input, output, "Skip PVS filtering")? {
        args.push("--no-pvs".into());
    }
    loop {
        let ticks = input_line(input, output, "Ticks", "48")?;
        if parse_ticks(OsStr::new(&ticks)).is_ok() {
            args.extend(os_args(&["--ticks", &ticks]));
            break;
        }
        writeln!(output, "Enter a positive tick count.")?;
    }
    Ok(args)
}

fn input_line(input: &mut impl BufRead, output: &mut impl Write, label: &str, default: &str) -> io::Result<String> {
    match prompt(input, output, label, default)? {
        Some(value) if value == ":back" => Err(io::ErrorKind::Interrupted.into()),
        Some(value) => Ok(value),
        None => Err(io::ErrorKind::UnexpectedEof.into()),
    }
}

fn choose(input: &mut impl BufRead, output: &mut impl Write, label: &str, choices: &[&str]) -> io::Result<String> {
    let label = format!("{label} ({})", choices.join("/"));
    loop {
        let value = input_line(input, output, &label, choices[0])?.to_ascii_lowercase();
        if choices.contains(&value.as_str()) {
            return Ok(value);
        }
        writeln!(output, "Enter one of {}.", choices.join(", "))?;
    }
}

fn yes(input: &mut impl BufRead, output: &mut impl Write, label: &str) -> io::Result<bool> {
    Ok(choose(input, output, label, &["n", "y"])? == "y")
}

fn prompt(input: &mut impl BufRead, output: &mut impl Write, label: &str, default: &str) -> io::Result<Option<String>> {
    if default.is_empty() {
        write!(output, "{label}: ")?;
    } else {
        write!(output, "{label} [{default}]: ")?;
    }
    output.flush()?;
    let mut line = String::new();
    if input.read_line(&mut line)? == 0 {
        return Ok(None);
    }
    let value = line.trim();
    Ok(Some(if value.is_empty() { default.to_owned() } else { value.to_owned() }))
}

fn os_args(values: &[&str]) -> Vec<OsString> {
    values.iter().copied().map(OsString::from).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ControllerKind, RendererKind, SensorResolution};

    fn choose_run(commands: &[u8]) -> Option<Options> {
        match select(&mut &commands[..], &mut Vec::new(), &empty_models_dir()).unwrap()? {
            Selection::Trial { options, .. } => Some(options),
            Selection::Learn(_) | Selection::Evaluate(_) => panic!("expected trial selection"),
        }
    }

    #[test]
    fn quick_presets_match_pipeline_defaults() {
        let baseline = choose_run(b"\n").unwrap();
        assert_eq!(baseline.sensor, SensorResolution::High);
        assert_eq!(baseline.population.neurons(), 8192);
        assert!(baseline.calibration);
        let cpu = choose_run(b"2\n").unwrap();
        assert!(cpu.renderer == RendererKind::Cpu);
        assert_eq!(cpu.population.neurons(), 8192);
        let scripted = choose_run(b"3\n").unwrap();
        assert!(scripted.controller == ControllerKind::Scripted);
        assert_eq!(scripted.sensor, SensorResolution::Baseline);
    }

    #[test]
    fn custom_map_paths_keep_spaces_and_use_the_shared_options_parser() {
        let custom = choose_run(b"4\nlif\ngpu\n513x257\n128k\na map.bsp\ny\na palette.lmp\n1 2 3 90\ny\n96\n").unwrap();
        assert_eq!(custom.map.as_deref(), Some(Path::new("a map.bsp")));
        assert_eq!(custom.palette.as_deref(), Some(Path::new("a palette.lmp")));
        assert!(custom.spawn.is_some());
        assert!(!custom.pvs && !custom.calibration);
        assert_eq!(custom.population.neurons(), 129024);
        assert_eq!(custom.ticks, 96);
    }

    #[test]
    fn custom_questions_allow_back_and_eof() {
        assert!(choose_run(b"4\n:back\nq\n").is_none());
        assert!(choose_run(b"4\n").is_none());
    }

    #[test]
    fn invalid_learning_settings_return_to_the_menu() {
        let commands = b"5\nclone\nbad/source@1\nbranch\ncalibration\nfull\n\n2\n0\n1\n";
        let mut output = Vec::new();
        let selection = select(&mut &commands[..], &mut output, &empty_models_dir()).unwrap();
        assert!(matches!(selection, Some(Selection::Trial { name: "baseline", .. })));
        assert!(String::from_utf8(output).unwrap().contains("Invalid learning settings"));
    }

    fn empty_models_dir() -> PathBuf {
        std::env::temp_dir().join(format!("mantis-model-selector-empty-{}", std::process::id()))
    }

    #[test]
    fn learning_menu_offers_both_checkpoint_formats_and_a_manual_save() {
        for commands in [
            &b"5\nclone\n\nbranch\nhall-moving\ndelta\n\n2\n0\n"[..],
            &b"5\nclone\n1\nbranch\ncalibration\nfull\n\n2\n1\n"[..],
        ] {
            assert!(matches!(
                select(&mut &commands[..], &mut Vec::new(), &empty_models_dir()).unwrap(),
                Some(Selection::Learn(_))
            ));
        }
        assert!(choose_run(b"5\n:back\nq\n").is_none());
        let action = learning_batch_end(&mut &b"s\n"[..], &mut Vec::new()).unwrap();
        assert!(matches!(action, BatchEnd::SaveAndContinue));
    }

    #[test]
    fn numbered_selection_pins_clone_sources_and_excludes_baseline_from_continue() {
        use crate::checkpoints::{Id, Progress};
        let summary = |name: &str, revision| ModelSummary {
            id: Id { name: name.to_owned(), revision },
            progress: Ok(Progress::default()),
        };
        let models = [summary(BASELINE, 1), summary("alpha", 2), summary("zeta", 1)];
        let mut output = Vec::new();
        let source = choose_model(&mut &b"2\n"[..], &mut output, &models, ModelAction::Clone).unwrap();
        assert_eq!(source, "alpha@2");
        output.clear();
        let destination = choose_model(&mut &b"2\n"[..], &mut output, &models, ModelAction::Continue).unwrap();
        assert_eq!(destination, "zeta");
        assert!(!String::from_utf8(output).unwrap().contains("baseline"));
    }
}
