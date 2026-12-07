use super::{parse_args, Options, USAGE};
use std::{
    error::Error,
    ffi::OsString,
    fs,
    io::{self, BufRead, Write},
    path::{Path, PathBuf},
};

const CHOICES: &str = "\
1  Run GPU baseline
2  Run CPU reference with baseline settings
3  Run scripted corridor
4  Configure a custom run
h  Show help
q  Quit";

struct Selection {
    name: &'static str,
    options: Options,
}

pub(super) fn run() -> Result<(), Box<dyn Error>> {
    println!("Mantis {}", env!("CARGO_PKG_VERSION"));
    let input = io::stdin();
    let output = io::stdout();
    loop {
        let selection = select(&mut input.lock(), &mut output.lock())?;
        let Some(mut selection) = selection else {
            return Ok(());
        };
        let result = (|| {
            selection.options.out = fresh_output(&selection.options.out, selection.name)?;
            println!("Output directory {}", selection.options.out.display());
            super::run(selection.options)
        })();
        if let Err(error) = result {
            eprintln!("Run failed: {error}");
        }
    }
}

fn select(input: &mut impl BufRead, output: &mut impl Write) -> io::Result<Option<Selection>> {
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
            "h" | "help" => {
                writeln!(output, "{USAGE}")?;
                continue;
            }
            "q" | "quit" => return Ok(None),
            _ => {
                writeln!(output, "Choose 1, 2, 3, 4, h, or q.")?;
                continue;
            }
        };
        match parse_args(args.into_iter()) {
            Ok(Some(options)) => return Ok(Some(Selection { name, options })),
            Ok(None) => writeln!(output, "{USAGE}")?,
            Err(error) => writeln!(output, "Invalid run settings: {error}")?,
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
            if coords.len() == 4 && coords.iter().all(|v| v.parse::<f64>().is_ok_and(f64::is_finite)) {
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
        if ticks.parse::<u32>().is_ok_and(|count| count > 0) {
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
    use crate::{ControllerKind, RendererKind, SensorResolution};

    fn choose_run(commands: &[u8]) -> Option<Selection> {
        select(&mut &commands[..], &mut Vec::new()).unwrap()
    }

    #[test]
    fn quick_presets_match_pipeline_defaults() {
        let baseline = choose_run(b"\n").unwrap().options;
        assert_eq!(baseline.sensor, SensorResolution::High);
        assert_eq!(baseline.population.neurons(), 8192);
        assert!(baseline.calibration);
        let cpu = choose_run(b"2\n").unwrap().options;
        assert!(cpu.renderer == RendererKind::Cpu);
        assert_eq!(cpu.population.neurons(), 8192);
        let scripted = choose_run(b"3\n").unwrap().options;
        assert!(scripted.controller == ControllerKind::Scripted);
        assert_eq!(scripted.sensor, SensorResolution::Baseline);
    }

    #[test]
    fn custom_map_paths_keep_spaces_and_use_the_shared_options_parser() {
        let custom = choose_run(b"4\nlif\ngpu\n513x257\n128k\na map.bsp\ny\na palette.lmp\n1 2 3 90\ny\n96\n").unwrap().options;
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
}
