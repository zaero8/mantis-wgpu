#![cfg(feature = "gpu-stub")]

use std::{
    io::Write,
    process::{Command, Stdio},
};

const PROGRAM: &str = env!("CARGO_BIN_EXE_mantis-wgpu");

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
    let mut child = Command::new(PROGRAM)
        .arg("menu")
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
    use std::{fs, time::{SystemTime, UNIX_EPOCH}};

    let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("mantis-smoke-{}-{stamp}", std::process::id()));
    fs::create_dir(&root).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) { let _ = fs::remove_dir_all(&self.0); }
    }
    let _cleanup = Cleanup(root.clone());
    let run = |args: &[&str]| {
        let result = Command::new(PROGRAM).args(args).arg("--models-dir").arg(&root).output().unwrap();
        assert!(result.status.success(), "{}", String::from_utf8_lossy(&result.stderr));
        result
    };
    run(&["learn", "--mode", "clone", "--model", "visor", "--arena", "hall-moving",
        "--episodes", "2", "--checkpoint-every", "1", "--checkpoint", "delta"]);
    let result = run(&["models", "--show", "visor@2"]);
    let recipe = String::from_utf8(result.stdout).unwrap();
    assert!(recipe.contains("arena=hall-moving"));
    assert!(recipe.contains("learning_rate=0.016"));
    let result = run(&["eval", "--model", "visor@2", "--arena", "hall-moving"]);
    let csv = String::from_utf8(result.stdout).unwrap();
    assert_eq!(csv.lines().count(), 241);
    assert!(csv.lines().skip(1).all(|line| line.starts_with("visor@2,")));
    let summary = String::from_utf8(result.stderr).unwrap();
    assert!(summary.contains("/240 estimates"));
    assert!(summary.contains("Fallback MAE"));
}
