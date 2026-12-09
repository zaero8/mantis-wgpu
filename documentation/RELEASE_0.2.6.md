# Project Mantis 0.2.6 release notes

Mantis 0.2.6 completes the first desktop-preparation patch series. The native executable provides a terminal menu and a command-line interface for browsing checkpoint revisions, resuming training, evaluating frozen weights, running a selected revision, and exporting a model. The calibration baseline still uses the 513 × 257 sensor and 8,192 LIF neurons.

## Build and launch

From the repository root, build the release executable with the locked dependency graph.

```sh
cargo build --release --locked -p mantis_lab --bin mantis-wgpu
```

The repository config places it in `../mantis-wgpu-target/release/`. On Windows the filename is `mantis-wgpu.exe`. Run it with `menu` for the terminal interface or `--version` to confirm the release. You can also build and launch the menu in one command.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- menu
```

## Data layout and upgrade

The normal menu startup creates `mantis-data/` beside the executable. Checkpoints are written under `mantis-data/models/` and generated results under `mantis-data/results/`. The executable's location determines the default even when it is launched from another working directory. Existing explicit overrides still work. `MANTIS_DATA_DIR` changes the common root, `--models-dir` changes the checkpoint location for commands that accept it, and `--out` selects a direct trial's output directory.

Older checkouts may have a sibling `models/` or `mantis-wgpu-memory/` directory. Open that store explicitly with `models --models-dir DIR`. To migrate into an empty portable store, copy the complete model tree to the new `mantis-data/models/` and preserve the directory names. A delta may depend on a revision in another model's directory. To move just one revision, export a full checkpoint instead.

The executable contains the calibration fixtures and fitting logic. A saved baseline and all trained models live in external `.mck` checkpoint files. Inspection and evaluation generate the baseline in memory if a pinned revision is absent. Cloning from the baseline materializes the shared `baseline@1` on disk.

## Checkpoint compatibility

| Format | Support in 0.2.6 | Resume behavior |
| --- | --- | --- |
| 1 | Reads full and delta checkpoints | Choose the arena, rate, and probe start as applicable when continuing |
| 2 | Reads full and delta checkpoints with a weight fingerprint and text recipe | Choose the arena, rate, and probe start as applicable when continuing |
| 3 | Written for new training revisions, with the effective arena, learning rate, next hall probe, and a checksum over the encoded checkpoint | `learn --mode resume` restores the saved settings from the latest revision |

Formats 1 and 2 can still serve as delta parents. Delta checkpoints retain the existing bounded-chain behavior. A full export preserves the revision number and historical parent reference while storing all weights needed to load the copy. Earlier readers require format 3 support to open a format 3 checkpoint, including a full export of one. Keep the original store when moving between executable versions.

## Model and run workflow

These examples assume a model named `visor` with a saved revision `visor@1`.

```sh
mantis-wgpu models --revisions
mantis-wgpu models --show visor@1
mantis-wgpu learn --mode resume --model visor --episodes 10
mantis-wgpu eval --model visor@1 --arena hall --control reversed-motion
mantis-wgpu --model visor@1 --ticks 48
mantis-wgpu models --export-full visor@1 --export-to exported-models
```

`resume` starts from the latest revision and restores its saved training settings. `continue` starts from the latest revision with settings selected for the new session. For example, a run that starts at probe 100 and completes 10 episodes saves 110 as the next probe. Use an explicit `NAME@REVISION` for evaluation, trial, or export when you want to reproduce a particular result.

A trial using a stored readout requires LIF, the 513 × 257 sensor, and 8,192 neurons. The trial's `run.txt` includes the resolved revision and weight fingerprint. Default trials use numbered output directories. A `complete` marker is written after successful output. The evaluation menu also marks its completed CSVs.

The library now returns structured hall results, including per-probe predictions, aggregate and depth-band metrics, and adapter details. `no-motion` exercises the invalid-probe gate. `reversed-motion` flips the lateral motion reported to the controller while preserving the actual move, frame pair, and reference depth. Its CLI CSV adds a `supplied_right` column so it can be compared with achieved motion.

## Verification and scope

The maintainer reported successful release-mode `cargo run` and `cargo build` after applying the seven implementation patches. The release patch changes the version metadata and documentation. A locked rebuild of 0.2.6 and a check that `mantis-wgpu --version` prints `mantis-wgpu 0.2.6` complete the local packaging check.

The workspace tests include portable launch and checkpoint coverage. A separate Vulkan workflow test exercises training, resume, a pinned trial, and full export, including a fingerprint match. On a Vulkan-capable build host, run:

```sh
cargo test --release --locked --workspace
cargo test --release --locked -p mantis_lab --test pipeline_cli -- --ignored
```

This is a terminal release. The packaged GUI, per-job cancellation and recovery, Windows writer-lock improvements, and model organization metadata remain desktop work. [Patch log](DESKTOP_PATCHES.md) · [CLI reference](CLI.md) · [GPU renderer guide](GPU_RENDERER.md)
