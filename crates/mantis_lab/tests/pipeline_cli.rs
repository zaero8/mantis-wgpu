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
