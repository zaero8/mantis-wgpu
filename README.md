# Project Mantis

Mantis is a headless simulation for studying motion-based depth estimation. A WGSL leaky integrate-and-fire (LIF) controller receives grayscale frames and achieved body motion. It estimates depth and issues movement intentions. The Rust world resolves movement and supplies independent reference depth.

**0.2.6** adds portable model storage, exact training resume, full checkpoint export, and trials that load a specific model revision. [Release notes](documentation/RELEASE_0.2.6.md) · [Changelog](CHANGELOG.md)

## Build and launch

From the workspace root, use a Rust toolchain, native linker, and Vulkan-capable driver. The GPU crates declare Rust 1.88 as their minimum.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- menu
```

The terminal menu offers the GPU baseline, CPU point-ray reference, scripted corridor, custom trials, training, and evaluation. The default trial uses the 513 × 257 sensor and 8,192 LIF neurons. Cargo places the release executable in `../mantis-wgpu-target/release/`.

## Models and results

The executable creates `mantis-data/` beside itself when the menu starts. Saved checkpoints live under `models/` and run outputs under `results/` within that folder. Calibration fixtures are compiled into the executable, and saved model weights are stored in separate `.mck` files.

After building, the following commands assume `mantis-wgpu` is on the command path.

```sh
mantis-wgpu learn --mode clone --model visor --arena hall --episodes 216 --checkpoint-every 216
mantis-wgpu models --revisions
mantis-wgpu eval --model visor@1 --arena hall
mantis-wgpu --model visor@1
```

Format 3 checkpoints retain the arena, rate, and next probe for `learn --mode resume`. Formats 1 and 2 remain readable. See the [CLI reference](documentation/CLI.md) for flags, data overrides, and output files. The [GPU renderer guide](documentation/GPU_RENDERER.md) describes the sensor pipeline and recorded benchmarks.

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
cargo test --release --locked -p mantis_lab -- --ignored
```

The ignored tests require Vulkan. They cover raster agreement, inference, feedback, checkpoint resume, trials from saved revisions, and full exports.

[Original Quake source](https://github.com/id-Software/Quake/tree/master/WinQuake).
