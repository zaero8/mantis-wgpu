# Mantis 0.2.6 CLI reference

## Launch

Run this command from the workspace root.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- menu
```

Cargo writes the release binary to `../mantis-wgpu-target/release/`. The examples below use `mantis-wgpu` as a command on the shell path. On Windows, the executable is `mantis-wgpu.exe`. Use `--help` for usage or `--version` to confirm `0.2.6`.

## Terminal menu

| Key | Action |
| --- | --- |
| `1` or Enter | GPU calibration trial |
| `2` | CPU point-ray reference trial |
| `3` | Scripted corridor |
| `4` | Custom trial |
| `5` | Train a model |
| `6` | List model heads |
| `7` | Evaluate a saved revision and write a CSV |
| `h`, `q` | Help, quit |

Enter accepts the displayed default. `:back` leaves the current setup. Enter paths with spaces directly in the menu.

## Direct runs and flags

With no arguments, Mantis runs a 48-tick GPU calibration trial at 513 × 257 with 8,192 LIF neurons. The scripted controller defaults to the bundled corridor, CPU rendering, and a 65 × 33 sensor. Both controller paths in this executable require Vulkan.

| Option | Meaning |
| --- | --- |
| `--controller lif\|scripted` | WGSL LIF controller or fixed Rust movement sequence. Default `lif`. |
| `--renderer gpu\|cpu` | Headless rasterization or CPU point rays. GPU rendering requires `lif`. |
| `--calibration` | Use the bundled calibration room. Mutually exclusive with `--map`. |
| `--map PATH` | Load an extracted BSP29 map up to 64 MiB. GPU rendering requires world faces. |
| `--world-only` | Omit imported inline brush models from rendering and collision. Otherwise maps with inline models are rejected. |
| `--spawn X Y Z YAW_DEG` | Override the authored player start with an EVO Y-up body origin and yaw in degrees. The calibration room supplies a fallback. |
| `--sensor 65x33\|129x65\|513x257` | Select a grayscale resolution. Each uses the same field of view. |
| `--neurons 384\|768\|1536\|8192\|128k` | Select the LIF population. `128k` is 129,024 neurons and requires `513x257`. |
| `--lif-feedback` | Enable supervisor feedback during a LIF calibration trial. Updates last for that trial. |
| `--model NAME[@REVISION]` | Load a stored readout. Requires LIF, 513 × 257, and 8,192 neurons. |
| `--models-dir DIR` | Select the model root for a trial using `--model`. |
| `--palette PATH` | Use a 768-byte Quake RGB palette with GPU rendering. The default is a grayscale ramp. |
| `--no-pvs` | Disable potentially visible set filtering for the GPU renderer. Frustum culling remains active. |
| `--ticks N` | Set a positive number of fixed ticks. Default 48. |
| `--out DIR` | Select an output directory. Existing trial files cause an error. |

```sh
mantis-wgpu --model visor@1 --ticks 24
mantis-wgpu --map "maps/example.bsp" --palette assets/palette.lmp
```

Default runs use numbered directories under `mantis-data/results/`. Ordinary trials write `start.pgm`, `final.pgm`, and `trial.csv`. LIF trials also write `lif_predictions.csv`. The `run.txt` record contains the runtime version, tick count, sensor, and population, plus the resolved revision and fingerprint when a model was selected. A `complete` marker indicates that output finished successfully.

Set `WGPU_ADAPTER_NAME` to a case-insensitive substring of the desired Vulkan adapter name. Mantis reports the available names if none match and warns when it selects a CPU device.

## Learning sessions

`learn` and menu option 5 train a 513 × 257, 8,192-neuron readout with supervisor depth feedback. A calibration episode runs 48 ticks. A hall episode evaluates one scripted lateral probe. Each episode resets transient controller state and retains the working weights.

| Mode | Starting point |
| --- | --- |
| `clone` | Create a named model from the built-in baseline or a revision selected with `--from`. |
| `continue` | Load the latest revision and use the settings selected for the new session. |
| `resume` | Load the latest format 3 training revision and restore its arena, rate, and next hall probe. |

| Option | Meaning |
| --- | --- |
| `--mode MODE`, `--model NAME` | Required. Model names use 1–48 lowercase ASCII letters, digits, hyphens, or underscores. `baseline` is reserved. |
| `--from NAME[@REVISION]` | Clone source. Default `baseline`. |
| `--arena calibration\|hall\|hall-moving` | Select the training arena for clone or continue. Default `calibration`. |
| `--learning-rate RATE` | Finite normalized LMS rate strictly between 0 and 2. Defaults are 0.08 for calibration and 0.016 for either hall. Rates above 1 can oscillate. |
| `--probe-start N` | Set the next probe for a hall clone or continuation, wrapping at the suite length. The default uses the cumulative episode count. |
| `--checkpoint full\|delta` | Request full or delta saves. Default `full`. |
| `--episodes N` | Set a positive episode count. Default 10. |
| `--checkpoint-every N` | Autosave interval. Default 10. In direct mode, set 0 to save at session end. |

Exact resume takes its arena, rate, and probe index from the checkpoint. Use `continue` to change these settings. In the menu, `c` runs another batch, `s` saves and continues, and `q` saves and returns to the menu.

A model admits one writer at a time. During active Unix training, Ctrl-C finishes the current episode and attempts to save completed work. Error recovery can save only when the live readout matches completed episodes. On Windows, an abrupt exit can leave a `.training.lock` marker. Remove it only after confirming that the model has no active writer.

### Train and evaluate in the vision hall

```sh
mantis-wgpu learn --mode clone --model visor --arena hall --episodes 216 --checkpoint-every 216
mantis-wgpu learn --mode resume --model visor --episodes 10
mantis-wgpu eval --model visor@1 --arena hall
```

| Hall | Training probes per cycle | Held-out evaluation probes |
| --- | ---: | ---: |
| `hall` | 216 | 48 |
| `hall-moving` | 1,080 | 240 |

The static training hall uses four textured panels and nominal depths from 28 to 128 map units. The moving hall evaluates five X offsets from −8 to 8 in four-unit steps. Both frames of each probe use the same brush pose. The moving-hall CSV reports the offset in `brush_x`.

## Evaluation metrics and controls

`eval --model NAME[@REVISION]` scores frozen weights. `--arena` chooses `hall` (default) or `hall-moving`. `--probe-step` accepts 0.75–7.5 map units and defaults to 4. The command writes per-probe CSV to stdout and its summary to stderr. Menu evaluation writes `evaluation.csv` and a `complete` marker in a numbered result directory.

| `--control` | Input change |
| --- | --- |
| `normal` | Use the paired frames and achieved motion. This is the default. |
| `no-motion` | Withhold motion to exercise the invalid-probe gate. |
| `shuffled` | Pair the current view with a previous view from another probe at the same brush pose. |
| `reversed-motion` | Flip the reported lateral-motion sign. The images, physical move, and depth label stay fixed. The CSV adds `supplied_right`. |

The summary reports coverage, answered-probe mean and median absolute depth error, MAE in `64 / depth`, invalid readouts, and depth bands. The constant comparison uses 64 map units on the same answered set. Fallback MAE assigns that constant to abstentions and scores the entire suite.

## Models and data paths

```sh
mantis-wgpu models
mantis-wgpu models --revisions
mantis-wgpu models --show visor@1
mantis-wgpu models --export-full visor@1 --export-to mantis-data/exports
```

A bare name selects the latest numbered revision. `NAME@REVISION` selects an exact file. `--revisions` includes older and unavailable revisions. `--show` reports the encoding, progress, fingerprint, and available training metadata. Baseline inspection and evaluation use an in-memory fit when `baseline@1` is absent. Cloning from that baseline saves it as a separate checkpoint.

The default `mantis-data/` root is beside the executable. It contains `models/` and `results/`. `MANTIS_DATA_DIR` overrides the root. `--models-dir` overrides the model location for commands that accept it. `learn`, `models`, and `eval` also accept `--memory-dir`. Relative paths supplied on the command line resolve from the working directory.

### Checkpoint formats

A full checkpoint contains 8,192 float32 weights and one bias. A delta stores changed indices and values and resolves its parent in the same model store. Mantis saves a full snapshot when it is smaller or the delta chain would exceed eight links. Publication requires hard-link support.

New training saves use format 3. Formats 1 and 2 remain readable. Full export preserves the identity and training metadata while storing all weights needed to load the revision. To migrate a legacy `models/` or `mantis-wgpu-memory/` directory, copy the complete model tree into an empty destination to preserve cross-model dependencies. See the [0.2.6 release notes](RELEASE_0.2.6.md).

## CPU diagnostic

The four-frame diagnostic runs without the GPU feature. Its optional positional argument sets the output directory.

```sh
cargo run --release --locked -p mantis_lab --no-default-features --bin mantis_lab -- mantis-data/results/cpu-diagnostic
```
