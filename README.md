# Project Mantis

Project Mantis is a headless simulation built on a simplified Rust port of the Aogera EVO game engine. A synthetic organism receives grayscale images and its achieved body motion. A leaky integrate-and-fire (LIF) neuron controller running in WGSL emits movement intentions. The CPU advances the 3D world, resolves collision, and records reference measurements for the supervisor.

Version **0.2.6** adds portable data storage, exact training resume, and ordinary trials that load a selected model revision. The baseline uses **GPU rasterization at 513 × 257 with 8,192 LIF neurons**. [Release notes](documentation/RELEASE_0.2.6.md) · [Changelog](CHANGELOG.md) · [GPU renderer guide](documentation/GPU_RENDERER.md)

## Start from the terminal

Use Cargo, a native linker, and a Vulkan-capable driver. The recorded baseline used Rust 1.97.1 and wgpu 27.0.1. The GPU crates declare Rust 1.88 as their minimum. The first build fetches the locked dependencies.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- menu
```

Each ordinary menu trial gets a fresh numbered directory under `mantis-data/results/` beside the executable, such as `mantis-data/results/baseline-001/`. Set `MANTIS_DATA_DIR` to choose a different base for both models and results. On a machine with several Vulkan adapters, set `WGPU_ADAPTER_NAME` to a substring of the adapter name. Select `h` for help or `q` to quit. From the shell, use `--help`, `--version`, or the [CLI reference](documentation/CLI.md).

## Train and evaluate Visor

Use **5 Learning** or `learn` to train a model, **6 List saved models** or `models` to browse revisions, and **7 Evaluate a model** or `eval` to score a frozen model. Use a name such as `visor` for the model and an ID such as `visor@1` to select a specific saved checkpoint. The built-in readout starts fitted to synthetic planar depth examples. Checkpoints live under `mantis-data/models/` beside the executable. They can be saved as full snapshots or deltas.

Start a new `visor` model in the static hall, then evaluate its first saved revision.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- \
  learn --mode clone --from baseline --model visor --arena hall \
  --episodes 216 --checkpoint-every 216
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- \
  eval --model visor@1 --arena hall
```

The moving-brush hall shifts a textured panel between probes. Both images in each probe use the same brush pose. Use `--arena hall-moving` to train and evaluate on that setup. Both halls default to a learning rate of `0.016`. Set `--learning-rate` to test a different rate. [CLI reference](documentation/CLI.md#train-and-evaluate-in-the-vision-hall)

Use `mantis-wgpu models --revisions` to browse revisions and `mantis-wgpu models --show visor@1` to inspect one. New training checkpoints use format 3. They save the effective arena, learning rate, and next probe for `learn --mode resume`. Formats 1 and 2 remain readable. Use `models --export-full visor@1 --export-to DIR` for a self-contained copy. [Checkpoint compatibility](documentation/RELEASE_0.2.6.md#checkpoint-compatibility)

When comparing revisions, use the same held-out arena, step length, and adapter. Read depth MAE alongside coverage and fallback MAE. Fallback MAE assigns the 64-map-unit constant to probes where the model abstains. [Evaluation flags](documentation/CLI.md#evaluation-metrics-and-controls)

## Run a trial directly

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu
```

The command runs **48 fixed ticks** in the built-in calibration room and writes to a numbered trial directory in `mantis-data/results/` beside the executable. It prints the adapter, calibration results, and the average time per tick. Use `--out` to choose a directory for a direct run. Choose a directory without an existing trial. To run a saved revision, use `mantis-wgpu --model visor@1 --ticks 48`.

| Output | Contents |
| --- | --- |
| `run.txt` | Trial version, tick count, sensor and population, plus the revision and fingerprint when a model was selected |
| `complete` | Marker written after the trial outputs are finished |
| `start.pgm`, `final.pgm` | The initial and final grayscale views |
| `trial.csv` | The originating and completed tick, selected intention, achieved body motion, and the CPU evaluator's center-ray depth |
| `lif_predictions.csv` | The LIF status and depth estimate, reference depth, and feedback flag for each observation tick |

In a recorded RX 580 run before 0.2.4, the full loop averaged **0.285 ms per tick**. Calibration returned estimates for **144 of 144 held-out planar probes**, with a mean absolute error of **13.00 map units**. In the live trial, the organism held at **20 map units** from the wall with zero blocked forward commands. The calibration score describes the planar test set. The live CSVs record the resulting behavior.

## Compare configurations

Pass `--renderer cpu` to run the baseline with the CPU point-ray renderer. Both calibration renderers use the same deterministic, world-anchored wall pattern. For a resolution or population comparison, hold the other settings fixed and use a separate output directory for each run.

```sh
cargo run --release -p mantis_lab --bin mantis-wgpu -- \
  --sensor 513x257 --neurons 384 --out ../mantis-wgpu-results/raster-384
cargo run --release -p mantis_lab --bin mantis-wgpu -- \
  --renderer cpu --out ../mantis-wgpu-results/cpu-baseline
```

| Option | Values and defaults |
| --- | --- |
| `--sensor` | `65x33`, `129x65`, or `513x257` (default) |
| `--neurons` | `384`, `768`, `1536`, `8192` (default), or `128k` (129,024) |
| `--renderer` | `gpu` (default for LIF) or `cpu` |
| `--ticks` | Positive tick count, default 48 |
| `--lif-feedback` | Enable online supervisor feedback in the LIF calibration room |

The three sensor sizes share the same field of view and center pixel. At 513 × 257, the 384- and 8,192-neuron presets sample every fourth pixel along each axis, for a 129 × 65 motion grid. The 8,192-neuron preset uses a 16 × 8 tile grid and eight self-motion channels per motion detector. The `128k` preset requires 513 × 257 and uses a 257 × 129 motion grid. Its three tile grids are 16 × 8, 32 × 16, and 64 × 32.

The scripted corridor is available with an explicit controller selection.

```sh
cargo run --release -p mantis_lab --bin mantis-wgpu -- \
  --controller scripted --out ../mantis-wgpu-results/scripted-corridor
```

The scripted controller defaults to CPU rendering at 65 × 33 and walks forward with periodic strafes and waits. The original four-frame CPU example runs independently.

```sh
cargo run --release -p mantis_lab --bin mantis_lab --no-default-features -- ../mantis-wgpu-results/cpu-diagnostic
```

## How the controller uses vision

A standalone baseline trial fits the linear depth readout on deterministic planar image pairs and reports held-out depth error and coverage. Learning sessions start from a saved readout. The calibration room uses four-map-unit lateral probes. During a run, WGSL derives motion features, integrates the LIF neurons, and chooses an intention. The policy advances when the estimated depth exceeds 32 map units and holds when the estimate reaches that threshold or two probes fail.

The stop threshold applies to the controller's estimate. The actual distance can differ, as it did in the baseline trial. At 513 × 257, the motion detectors use offsets of 8, 16, 32, and 64 pixels. A four-unit probe at 24 map units shifts a frontal wall by about 85 pixels, past the largest detector offset.

Online feedback is off by default. When enabled in the calibration room, the CPU evaluator supplies a normalized residual after scoring a valid probe. The observation still consists of luminance and achieved motion. The supervisor retains access to exact depth and world state.

## Build and runtime files in Git

Cargo places its build directory beside the checkout. The executable creates `mantis-data/` beside itself. Keep custom outputs, alternate model stores, and exports inside a `mantis-data/` directory when working inside the checkout. For example, use `--out mantis-data/results/my-trial` or `--export-to mantis-data/exports` from the repository root. These paths and checkpoint files are ignored by Git.

After a bulk stage, review what will be committed.

```sh
git diff --cached --stat
```

To check whether previously tracked files now match an ignore rule, run `git ls-files -ci --exclude-standard`. Review each reported path before removing it from the index.

## Workspace and verification

| Crate | Responsibility |
| --- | --- |
| `mantis_world` | BSP29 collision and point queries, spawn admission, typed actions, and fixed-tick transitions |
| `mantis_cpu_renderer` | Reference point-ray rendering and grayscale frames |
| `mantis_wgpu_renderer` | Static BSP29 scene preparation and headless indexed rasterization |
| `mantis_lab` | Arena, sensor, controller, evaluator, trial output, and model checkpoints |

```sh
cargo test --release --locked --workspace
cargo test --release --locked -p mantis_lab --test lif_vulkan -- --ignored
cargo test --release --locked -p mantis_lab --test raster_vulkan -- --ignored
cargo test --release --locked -p mantis_lab --test pipeline_cli moving_hall_train_save_and_evaluate -- --ignored
```

The ignored tests need a Vulkan adapter. They cover inference and feedback, calibration image agreement, baked materials, and the 8,192-neuron raster path. The pipeline test trains, saves, reloads, and evaluates a moving-hall model.

[Original Quake source](https://github.com/id-Software/Quake/tree/master/WinQuake).
