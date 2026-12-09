# Project Mantis 0.2.6 CLI reference

The `mantis-wgpu` executable runs fixed-tick trials and can train a saved LIF model across multiple episodes. Use the terminal menu for interactive experiments or pass flags for repeatable commands and scripts.

## Launch

Run these commands from the repository root.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- menu
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- --help
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- --version
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- learn --help
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- models
```

The first `--` separates Cargo's options from Mantis's arguments. The bundled Cargo configuration places the release executable in `../mantis-wgpu-target/release/`. When running that executable directly, omit the Cargo command and the separator. On Windows the executable has an `.exe` extension.

To check which executable you are using, run `mantis-wgpu --version`. This release prints `mantis-wgpu 0.2.6`.

## Terminal menu

| Selection | Run |
| --- | --- |
| `1` or Enter | GPU baseline with 513 × 257 grayscale images and 8,192 LIF neurons in the calibration room |
| `2` | CPU point-ray reference with the same sensor, population, and calibration settings |
| `3` | Scripted corridor at 65 × 33 with CPU rendering |
| `4` | Custom run with prompts for the relevant controller, renderer, sensor, population, map, and trial settings |
| `5` | Learning setup for a new or existing model |
| `6` | List saved models and their latest revisions |
| `7` | Evaluate a saved revision and write an evaluation CSV in a numbered results directory |
| `h` | Show command-line help |
| `q` | Exit |

Press Enter to accept a default inside the custom setup. Type `:back` to discard the current setup and return to the menu. Enter map and palette paths directly, including any spaces, without adding shell quotes. Each ordinary menu trial creates a numbered directory inside the portable results folder, such as `mantis-data/results/baseline-001`. The menu returns after a trial finishes or reports an error. End of input exits cleanly.

## Learning sessions

Select **5 Learning**. First choose **clone** to start a new named model, **continue** to use an existing model with selected settings, or **resume** to use its saved arena, rate, and probe cursor. Choose the model by number or name. Clone also accepts an explicit revision such as `depth-lab@2`. Then choose the arena, checkpoint format, learning rate, episode count per batch, and autosave interval. After a batch, `c` runs another batch, `s` saves and runs another batch, and `q` saves and returns to the menu. An autosave at that same boundary satisfies the manual save.

The learning arenas use GPU rendering at 513 × 257, 8,192 LIF neurons, and supervisor depth feedback. The default calibration arena runs 48 ticks from the room spawn. The two hall modes run one scripted lateral probe per episode across multiple starting poses. Each episode resets transient LIF state and keeps the working readout weights in VRAM. Resume starts with a new episode. A regular trial with `--lif-feedback` keeps its weight updates for that trial. Use `learn` or **5 Learning** to save them across sessions.

### Checkpoint formats

A full `.mck` stores 8,192 readout weights and one bias as 32-bit floats. The header records training episode and update counts and the parent revision when available. A delta records weight indices and their new values and uses its parent to reconstruct the full readout. The built-in baseline is fitted to synthetic depth examples and starts with zero online training episodes.

| Format | Behavior | When to choose it |
| --- | --- | --- |
| `full` | Saves a self-contained weight snapshot. | A revision you want to copy, archive, or load without its ancestors. |
| `delta` | Stores the indices and exact values of changed weights. It saves a full snapshot whenever that is smaller or a new delta would exceed eight links. | Local training with sparse changes and shared history. Keep each delta's parent revisions in the same memory directory. |

### Model folder

Mantis looks for `mantis-data/models/` beside the executable regardless of the working directory. The terminal menu creates the `mantis-data/` root on startup. Set `MANTIS_DATA_DIR` to override the base for both models and results, or pass `--models-dir DIR` to override just the model directory. Each model is a named subfolder with numbered `.mck` checkpoint files. The menu and `mantis-wgpu models` show each model's latest revision in alphabetical order, with the built-in baseline first. An unreadable checkpoint or missing delta parent is shown as unavailable. Older revisions can still be cloned by name and revision.

Inspection and evaluation generate the built-in baseline in memory when there is no pinned checkpoint. A clone materializes `baseline@1` as a separate checkpoint file, and later sessions reuse it. Use `models --revisions` to see each stored revision and its availability. Each save publishes a new numbered file in the model’s folder. The name `visor` refers to its latest saved revision. Use `visor@1` to select its first checkpoint. Checkpoint publishing needs a filesystem with hard-link support.

`mantis-wgpu models --show visor@2` prints the checkpoint's encoding, progress, and FNV-1a weight fingerprint. New training checkpoints include the starting revision and its fingerprint, arena, learning rate, probe order and offset, adapter and driver details, project version, and the requested checkpoint settings. Format 1 files can still be loaded and used as delta parents. External readers need format 3 support to open newly written training checkpoints. Compare runs on the same GPU and driver when possible because floating-point calculations can differ across adapters.

Only one learning session can write a given model at a time. On Unix, Ctrl-C during training finishes the current episode and saves completed work before ending the session. After a training error, Mantis attempts a recovery save when the weights still correspond to completed episodes. If recovery fails it reports the unsaved work and the last checkpoint. A force kill or device failure can still lose unsaved updates. Unix releases the advisory lock when the process exits. On other platforms an abrupt exit may leave a `.training.lock` file. Remove it only after verifying that the model has no active writer.

For a legacy store, use `mantis-wgpu models --models-dir ../mantis-wgpu-memory` (or pass the old `models/` path). To migrate into an empty portable store, copy the entire existing model tree to `mantis-data/models/`, keeping its subdirectory names and checkpoint ancestry intact.

### Direct learning flags

Run `mantis-wgpu learn --help` for the training flags or `mantis-wgpu models --help` for catalog options.

| Option | Meaning |
| --- | --- |
| `--mode clone\|continue\|resume` | Required. Clone, continue with selected settings, or resume using the saved settings. |
| `--model NAME` | Required destination name. Use 1–48 lowercase letters, digits, hyphens, or underscores. The name `baseline` is reserved. |
| `--from MODEL[@REVISION]` | Source in clone mode. Use `baseline` by default, a model name for its latest revision, or an exact source such as `depth-lab@2`. |
| `--checkpoint full\|delta` | Checkpoint format. Default `full`. |
| `--arena calibration\|hall\|hall-moving` | Choose the original calibration room, static hall, or moving-brush hall. Default `calibration`. |
| `--learning-rate RATE` | Finite normalized LMS rate strictly between 0 and 2. Values above 1 can oscillate on repeated probes. Default `0.016` for either hall and `0.08` for calibration. Each session prints the rate it uses. Exact resume restores the saved rate. Use this flag with clone or continue. |
| `--probe-start N` | Start either hall at a chosen probe index, wrapping at the end of the training suite. Clone and continue default to the model’s cumulative episode count. Exact resume uses the saved next probe. Use `--probe-start 0` for an explicitly aligned comparison. |
| `--episodes N` | Positive number of episodes in the direct session. Default 10. |
| `--checkpoint-every N` | Autosave interval in episodes. Default 10. Use `0` to save only at session end in direct mode. |
| `--models-dir DIR` | Override the default model checkpoint directory for `learn`, `models`, `eval`, or `menu`. The first three commands also accept `--memory-dir`. |
| `-h`, `--help` | Print learning usage. |

List the available models, then start from the shared visual baseline and save every five episodes. Continue the same model and save a self-contained snapshot at the end of the next session.

```sh
mantis-wgpu models

mantis-wgpu learn --mode clone --from baseline --model depth-lab \
  --checkpoint delta --episodes 20 --checkpoint-every 5

mantis-wgpu learn --mode continue --model depth-lab \
  --checkpoint full --episodes 10 --checkpoint-every 0
```

### Train and evaluate in the vision hall

The hall is 448 × 128 × 448 map units, with four fixed textured panels in the training BSP. One cycle covers 216 probe cases at depths from 28 to 128 map units. The host scripts a left or right strafe and the controller receives the pose change achieved by physics. The CPU independently queries center-ray depth, and the hall uses a default readout learning rate of 0.016.

The evaluation BSP has a separate panel shape and texture. `eval` scores 48 fixed probes with a frozen readout. Direct commands emit one CSV row per probe to stdout and report summary metrics to stderr.

These commands start a new model named `visor` from the built-in baseline. They save one checkpoint after a full pass through the static hall and then evaluate it there.

```sh
mantis-wgpu eval --model baseline --arena hall
mantis-wgpu learn --mode clone --from baseline --model visor \
  --arena hall --episodes 216 --checkpoint-every 216
mantis-wgpu eval --model visor@1 --arena hall
```

### Moving-brush hall

Choose `hall-moving` in **5 Learning** or pass `--arena hall-moving` to `learn`. One textured panel moves in four-map-unit steps along the X axis between probes, through offsets of −8, −4, 0, 4, and 8. Its pose stays fixed for the two frames of each lateral probe. The CPU selects the matching point and body hulls, and the GPU translates that panel's faces while keeping their texture coordinates attached to the brush.

A full cycle covers 1,080 training probes. The held-out map covers 240 evaluation probes with its own moving panel. The moving-hall CSV adds the `brush_x` column in map units. The learner receives the same grayscale and body-motion inputs in both modes.

This example continues the `visor` model above from `visor@1`. The two saves become `visor@2` and `visor@3`. Evaluate the starting and final revisions on the same moving hall. Evaluate static depth separately to check retention. `--probe-start 0` starts the moving-hall sequence at its first probe.

```sh
mantis-wgpu eval --model visor@1 --arena hall-moving
mantis-wgpu learn --mode continue --model visor --arena hall-moving \
  --probe-start 0 --episodes 1080 --checkpoint-every 540 --learning-rate 0.016
mantis-wgpu eval --model visor@3 --arena hall-moving
mantis-wgpu eval --model visor@3 --arena hall
```

### Evaluation metrics and controls

Coverage counts answered probes across the entire suite. The summary reports mean and median absolute depth error on answered probes and MAE in the training target `64 / depth`. It compares the learned depth estimates with a 64-map-unit constant on the same answered probes. Fallback MAE substitutes that constant for abstentions and includes every probe. Read it alongside coverage, the invalid-readout count, and the depth-band breakdown. Depth estimates past the sensor range are marked as invalid readouts.

| Evaluation option | Meaning |
| --- | --- |
| `--probe-step UNITS` | Lateral step length from 0.75 through 7.5 map units. The default is 4. |
| `--control normal\|no-motion\|shuffled\|reversed-motion` | Use the original paired frames and motion, withhold the motion input while keeping both frames, or replace the previous view with one from a different probe at the same brush pose. The no-motion control exercises the model’s invalid-probe gate. Reversed motion flips the lateral motion provided to LIF and leaves the physical move and depth label fixed. Default `normal`. |

Run the same revision and probe step under both normal and shuffled conditions.

```sh
mantis-wgpu eval --model visor@3 --arena hall-moving --probe-step 6 --control normal
mantis-wgpu eval --model visor@3 --arena hall-moving --probe-step 6 --control shuffled
```

For a learning-rate comparison, clone an exact saved revision into a new model and repeat the same episode and checkpoint schedule with another rate, such as `--learning-rate 0.008`.

To exercise the save, reload, and evaluation path on a machine with Vulkan, run `cargo test --locked -p mantis_lab --test pipeline_cli moving_hall_train_save_and_evaluate -- --ignored`.

## Direct runs and flags

Running `mantis-wgpu` without arguments launches the GPU baseline directly. The default arena is the calibration room, with 48 ticks, PVS filtering enabled, and online LIF feedback off. Default output goes to `mantis-data/results/` beside the executable. A relative path passed with `--out` is resolved against the current working directory. The scripted controller defaults to the bundled corridor, CPU rendering, and a 65 × 33 sensor.

Set `WGPU_ADAPTER_NAME` to select a Vulkan adapter by a case-insensitive name substring, such as `WGPU_ADAPTER_NAME="RX 580"`. Mantis reports available names if the selection fails and warns when a CPU Vulkan device is selected.

| Option | Meaning |
| --- | --- |
| `-h`, `--help` | Print usage, the flag list, and default presets. `menu --help` also opens this help without running a trial. |
| `-V`, `--version` | Print the executable and release version. Use as a standalone option. |
| `--controller lif\|scripted` | `lif` runs the WGSL depth and intention controller. `scripted` runs a fixed sequence of movements through the GPU transport stub. Default `lif`. |
| `--renderer gpu\|cpu` | `gpu` rasterizes static BSP29 faces on the LIF device. `cpu` casts point rays. The default follows the controller. `gpu` requires `lif`. Both renderers in this executable use Vulkan for controller transport or compute. |
| `--calibration` | Explicitly select the bundled planar calibration room and its stimulus and movement settings. Available with either controller. Mutually exclusive with `--map`. |
| `--map PATH` | Load an extracted BSP29 file, up to 64 MiB. A GPU-rendered map needs world faces. The CPU path can use maps containing point and collision geometry only. |
| `--world-only` | Allow an imported map with inline brush models by omitting those models from rendering and collision. Without this option, the loader rejects maps containing inline models. |
| `--spawn X Y Z YAW_DEG` | Override the map's spawn with an EVO Y-up body origin in map units and yaw in degrees. Otherwise Mantis uses the authored player start or the calibration fallback. |
| `--sensor 65x33\|129x65\|513x257` | Set the grayscale image dimensions. These sizes share a field of view and center pixel. Default `513x257` for LIF and `65x33` for scripted runs. |
| `--neurons 384\|768\|1536\|8192\|128k` | Choose the LIF population. `129024` is an alias for `128k`. The default is `8192`. The 128k preset requires `513x257`. |
| `--lif-feedback` | Apply supervisor depth feedback during a LIF calibration-room run. The default is off. |
| `--model NAME[@REVISION]` | Run a saved or built-in readout. Requires LIF, 513 × 257, and 8,192 neurons. |
| `--models-dir DIR` | Override the model root for a trial using `--model`. |
| `--palette PATH` | Load an optional 768-byte Quake RGB palette for the GPU renderer. Without one, embedded mip texture indices map to a grayscale ramp. |
| `--no-pvs` | Disable BSP potentially visible set filtering on the GPU renderer's draw path. Frustum culling still runs. |
| `--ticks N` | Run a positive integer number of fixed ticks, default 48. |
| `--out DIR` | Override the default portable results directory for a direct run. Existing trial artifacts cause an error. Default runs choose their own numbered directories. |

## Examples

Run a shorter baseline and keep its output separate.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- \
  --ticks 24 --out ../mantis-wgpu-results/baseline-short
```

Run a custom map with its palette.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- \
  --map "/path/to/my map.bsp" --palette /path/to/gfx/palette.lmp \
  --out ../mantis-wgpu-results/custom-map
```

Run the original four-frame CPU diagnostic without the GPU feature. Its optional positional directory overrides the same portable results default.

```sh
cargo run --release --locked -p mantis_lab --bin mantis_lab --no-default-features -- ../mantis-wgpu-results/cpu-diagnostic
```

The architecture, supported assets, and calibration benchmarks are described in the [GPU renderer guide](GPU_RENDERER.md).

### Exact resume

New training checkpoints use format 3 and record the effective arena, rate, and next hall probe. Use `mantis-wgpu learn --mode resume --model NAME` to resume from the latest checkpoint without changing those settings. Use `continue` to select a new recipe or to load a legacy checkpoint with explicitly chosen settings. Formats 1 and 2 remain readable and can serve as delta parents.

### Trial with a saved readout

Run `mantis-wgpu --model visor@3 --ticks 48` to use that checkpoint in the ordinary calibration trial. A saved readout needs LIF, the 513 × 257 sensor, and 8,192 neurons. The run records the resolved revision and fingerprint in `run.txt` and creates a `complete` marker after writing its outputs. A directory with existing trial artifacts is rejected.

### Portable full export

Use `mantis-wgpu models --export-full visor@3 --export-to /path/to/models` to write a self-contained copy in that model store. The export preserves the revision number, training metadata, and historical parent reference. The copy opens without that parent. Existing destination revisions are rejected.
