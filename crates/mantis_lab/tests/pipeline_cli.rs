#![cfg(feature = "gpu-stub")]

use std::{
    fs, io::Write, path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
    process::{Command, Stdio},
};

const PROGRAM: &str = env!("CARGO_BIN_EXE_mantis-wgpu");

struct TestDirectory(PathBuf);

impl TestDirectory {
    fn new() -> Self {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let path = std::env::temp_dir().join(format!("mantis-smoke-{}-{stamp}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(directory: &Path, args: &[&str]) -> std::process::Output {
    let output = Command::new(PROGRAM).args(args).arg("--models-dir").arg(directory).output().unwrap();
    assert!(output.status.success(), "{}", String::from_utf8_lossy(&output.stderr));
    output
}

#[test]
fn help_and_version_exit_without_starting_a_trial() {
    for args in [&["--help"][..], &["-h"][..], &["menu", "--help"][..]] {
        let result = Command::new(PROGRAM).args(args).output().unwrap();
        assert!(result.status.success());
        let text = String::from_utf8(result.stdout).unwrap();
        assert!(text.contains("mantis-wgpu menu"));
        assert!(text.contains("--version"));
        assert!(text.contains("documentation/CLI.md"));
    }
    for flag in ["--version", "-V"] {
        let result = Command::new(PROGRAM).arg(flag).output().unwrap();
        assert!(result.status.success());
        let text = String::from_utf8(result.stdout).unwrap();
        assert_eq!(text.trim(), concat!("mantis-wgpu ", env!("CARGO_PKG_VERSION")));
    }
}

#[test]
fn menu_can_show_help_and_quit_without_starting_a_trial() {
    let root = TestDirectory::new();
    let mut child = Command::new(PROGRAM)
        .arg("menu")
        .env("MANTIS_DATA_DIR", &root.0)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"h\nq\n").unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success());
    let text = String::from_utf8(result.stdout).unwrap();
    assert!(text.contains("Run GPU baseline"));
    assert!(text.contains("Usage: mantis-wgpu"));
}

#[test]
#[ignore = "requires a working Vulkan adapter"]
fn moving_hall_train_save_and_evaluate() {
    let root = TestDirectory::new();
    let cli = |args: &[&str]| run(&root.0, args);
    cli(&["learn", "--mode", "clone", "--model", "visor", "--arena", "hall-moving",
        "--episodes", "2", "--checkpoint-every", "1", "--checkpoint", "delta"]);
    let result = cli(&["models", "--show", "visor@2"]);
    let recipe = String::from_utf8(result.stdout).unwrap();
    assert!(recipe.contains("arena=hall-moving"));
    assert!(recipe.contains("learning_rate=0.016"));
    let result = cli(&["eval", "--model", "visor@2", "--arena", "hall-moving"]);
    let csv = String::from_utf8(result.stdout).unwrap();
    assert_eq!(csv.lines().count(), 241);
    assert!(csv.lines().skip(1).all(|line| line.starts_with("visor@2,")));
    let summary = String::from_utf8(result.stderr).unwrap();
    assert!(summary.contains("/240 estimates"));
    assert!(summary.contains("Fallback MAE"));
}

#[test]
fn menu_uses_the_executable_directory_and_listing_is_read_only() {
    let root = TestDirectory::new();
    let installed = root.0.join("installed");
    let other = root.0.join("elsewhere");
    fs::create_dir(&installed).unwrap();
    fs::create_dir(&other).unwrap();
    let executable = installed.join(Path::new(PROGRAM).file_name().unwrap());
    fs::copy(PROGRAM, &executable).unwrap();
    let data = installed.join("mantis-data");

    let listing = Command::new(&executable).current_dir(&other).env_remove("MANTIS_DATA_DIR")
        .arg("models").output().unwrap();
    assert!(listing.status.success());
    assert!(!data.exists());

    let mut menu = Command::new(&executable).current_dir(&other).env_remove("MANTIS_DATA_DIR")
        .arg("menu").stdin(Stdio::piped()).stdout(Stdio::piped()).spawn().unwrap();
    menu.stdin.take().unwrap().write_all(b"q\n").unwrap();
    assert!(menu.wait_with_output().unwrap().status.success());
    assert!(data.is_dir());
    assert!(!other.join("mantis-data").exists());
}

#[test]
#[ignore = "requires a working Vulkan adapter"]
fn saved_cursor_resumes_and_the_exact_revision_can_run_and_export() {
    let root = TestDirectory::new();
    let models = root.0.join("models");
    run(&models, &["learn", "--mode", "clone", "--model", "visor", "--arena", "hall",
        "--episodes", "2", "--probe-start", "100", "--learning-rate", "0.008"]);
    run(&models, &["learn", "--mode", "resume", "--model", "visor", "--episodes", "1"]);
    let show = run(&models, &["models", "--show", "visor@2"]);
    let details = String::from_utf8(show.stdout).unwrap();
    assert!(details.contains("Resume hall at learning rate 0.008, next probe Some(103)"));
    let fingerprint = details.lines().find_map(|line| line.strip_prefix("Weights FNV-1a/64 ")).unwrap();

    let trial = root.0.join("pinned-trial");
    run(&models, &["--model", "visor@2", "--out", trial.to_str().unwrap(), "--ticks", "2"]);
    assert!(trial.join("complete").is_file());
    let record = fs::read_to_string(trial.join("run.txt")).unwrap();
    assert!(record.contains("model=visor@2"));
    let expected_fingerprint = format!("weights_fnv1a64={fingerprint}");
    assert!(record.contains(expected_fingerprint.as_str()));

    let exported = root.0.join("exported");
    run(&models, &["models", "--export-full", "visor@2", "--export-to", exported.to_str().unwrap()]);
    let show = run(&exported, &["models", "--show", "visor@2"]);
    assert!(String::from_utf8(show.stdout).unwrap().contains(fingerprint));
}
