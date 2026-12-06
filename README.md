# Project Mantis

Project Mantis is a headless simulation based on simplified Rust port of Aogera EVO game engine. A synthetic organism receives grayscale images and its achieved body motion. A leaky integrate-and-fire (LIF) neuron controller running in WGSL emits movement intentions. The CPU advances the 3D world, resolves collision, and records reference measurements for the supervisor.

The default run uses **GPU rasterization at 513 × 257 with 8,192 LIF neurons**. See GPU_RENDERer.md in documentation folder for more details about BSP29 loader, render passes, sensor interface, and measured performance.

## Run the baseline

Use Cargo, a native linker, and a Vulkan-capable driver. Tested with wgpu 27.0.1 and rustc 1.97.1 with Rust 1.88 as minimum. The first build fetches dependencies.

```sh
cargo run --release -p mantis_lab --bin mantis_pipeline -- --out ../mantis-baseline
```

The command runs **48 fixed ticks** in the built-in calibration room. It prints the adapter, calibration results, and the average time per tick. Running without `--out` writes to `frames`. Use separate output directories when comparing runs because a new run overwrites same-named files in its output directory.

| Output | Contents |
| --- | --- |
| `start.pgm`, `final.pgm` | The initial and final grayscale views |
| `trial.csv` | The originating and completed tick, selected intention, achieved body motion, and the CPU evaluator's center-ray depth |
| `lif_predictions.csv` | The LIF status and depth estimate, reference depth, and feedback flag for each observation tick |

In the recorded RX 580 baseline, the full loop averaged **0.285 ms per tick**. Calibration returned estimates for **144 of 144 held-out planar probes**, with a mean absolute error of **13.00 map units**. In the live trial, the organism held at **20 map units** from the wall with zero blocked forward commands. The calibration score describes the planar test set. The live CSVs record the resulting behavior.

## Compare configurations

Pass `--renderer cpu` to run the baseline with the CPU point-ray renderer. Both calibration renderers use the same deterministic, world-anchored wall pattern. For a resolution or population comparison, hold the other settings fixed and use a separate output directory for each run.

```sh
cargo run --release -p mantis_lab --bin mantis_pipeline -- \
  --sensor 513x257 --neurons 384 --out ../mantis-raster-384
cargo run --release -p mantis_lab --bin mantis_pipeline -- \
  --renderer cpu --out ../mantis-cpu-baseline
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
cargo run --release -p mantis_lab --bin mantis_pipeline -- \
  --controller scripted --out corridor_frames
```

The scripted controller defaults to CPU rendering at 65 × 33 and walks forward with periodic strafes and waits. The original four-frame CPU example runs independently.

```sh
cargo run --release -p mantis_lab --bin mantis_lab --no-default-features -- frames
```


## How the controller uses vision

At startup, Rust fits the linear depth readout on deterministic planar image pairs and reports held-out depth error and coverage. The calibration room uses four-map-unit lateral probes. During a run, WGSL derives motion features, integrates the LIF neurons, and chooses an intention. The policy advances when the estimated depth exceeds 32 map units and holds when the estimate reaches that threshold or two probes fail.

The stop threshold applies to the controller's estimate. The actual distance can differ, as it did in the baseline trial. At 513 × 257, the motion detectors use offsets of 8, 16, 32, and 64 pixels. A four-unit probe at 24 map units shifts a frontal wall by about 85 pixels, past the largest detector offset.

Online feedback is off by default. When enabled in the calibration room, the CPU evaluator supplies a normalized residual after scoring a valid probe. The observation still consists of luminance and achieved motion. The supervisor retains access to exact depth and world state.

## Workspace and verification

| Crate | Responsibility |
| --- | --- |
| `mantis_world` | BSP29 collision and point queries, spawn admission, typed actions, and fixed-tick transitions |
| `mantis_cpu_renderer` | Reference point-ray rendering and grayscale frames |
| `mantis_wgpu_renderer` | Static BSP29 scene preparation and headless indexed rasterization |
| `mantis_lab` | Arena, sensor, controller, evaluator, and trial output integration |

```sh
cargo test --release --workspace
cargo test --release -p mantis_lab --test lif_vulkan -- --ignored
cargo test --release -p mantis_lab --test raster_vulkan -- --ignored
```

The two ignored suites need a Vulkan adapter. They cover inference and feedback, CPU and GPU calibration image agreement, baked materials, and the 8,192-neuron raster path.

[Original Quake source](https://github.com/id-Software/Quake/tree/master/WinQuake).
