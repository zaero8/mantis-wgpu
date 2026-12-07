# Project Mantis 0.2.2 CLI reference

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

## Terminal menu

| Selection | Run |
| --- | --- |
| `1` or Enter | GPU baseline with 513 × 257 grayscale images and 8,192 LIF neurons in the calibration room |
| `2` | CPU point-ray reference with the same sensor, population, and calibration settings |
| `3` | Scripted corridor at 65 × 33 with CPU rendering |
| `4` | Custom run with prompts for the relevant controller, renderer, sensor, population, map, and trial settings |
| `5` | Learning setup for a new or existing model |
| `h` | Show command-line help |
| `q` | Exit |

Press Enter to accept a default inside the custom setup. Type `:back` to discard the current setup and return to the menu. Enter map and palette paths directly, including any spaces, without adding shell quotes. Each ordinary menu trial creates a numbered directory inside the sibling results folder, such as `../mantis-wgpu-results/baseline-001`. The menu returns after a trial finishes or reports an error. End of input exits cleanly.

## Learning sessions

Select **5 Learning**. First choose **clone** to start a new named model from a checkpoint, or **continue** to resume an existing model. Choose the model by number or name. Clone also accepts an explicit revision such as `depth-lab@2`. Then choose **full** or **delta**, set the episode count per batch, and set the autosave interval. After a batch, `c` runs another batch, `s` saves and runs another batch, and `q` saves and returns to the menu. An autosave at that same boundary satisfies the manual save.

Learning uses the bundled GPU calibration room at 513 × 257 with 8,192 LIF neurons and supervisor depth feedback. Each 48-tick episode starts at the room spawn and resets the transient LIF state. Weights stay in VRAM across episodes. Resume starts with a new episode. A regular trial with `--lif-feedback` keeps its weight updates for that trial. Use `learn` or **5 Learning** to save them across sessions.

### Checkpoint formats

A full version 1 `.mck` stores 8,192 readout weights and one bias as 32-bit floats. The header records training episode and update counts and the parent revision when available. A delta records weight indices and their new values and uses its parent to reconstruct the full readout. The built-in baseline is fitted to synthetic depth examples and starts with zero online training episodes.

| Format | Behavior | When to choose it |
| --- | --- | --- |
| `full` | Saves a self-contained weight snapshot. | A revision you want to copy, archive, or load without its ancestors. |
| `delta` | Stores the indices and exact values of changed weights. It saves a full snapshot whenever that is smaller or a new delta would exceed eight links. | Local training with sparse changes and shared history. Keep each delta's parent revisions in the same memory directory. |

### Model folder

Mantis looks for `models/` beside the workspace used to build the executable. Each model is a named subfolder with numbered `.mck` checkpoint files. The menu and `mantis-wgpu models` show each model's latest revision in alphabetical order, with the built-in baseline first. An unreadable checkpoint or missing delta parent is shown as unavailable. Older revisions can still be cloned by name and revision.

The first clone from the built-in baseline saves the shared `baseline@1` checkpoint. Later sessions reuse it. Each save publishes a new numbered file in the model's folder. An interruption can lose the episodes since the latest successful save. Checkpoint publishing needs a filesystem with hard-link support.

If `models/` is absent, Mantis uses an existing sibling `mantis-wgpu-memory/` directory. You can rename that directory to `models/` as a unit to keep the parent revisions together. When both directories exist, `models/` is the default. Use `mantis-wgpu models --models-dir ../mantis-wgpu-memory` to list the old directory explicitly.

### Direct learning flags

Run `mantis-wgpu learn --help` for the training flags or `mantis-wgpu models --help` for catalog options.

| Option | Meaning |
| --- | --- |
| `--mode clone\|continue` | Required. Create a new model or continue the latest revision of an existing one. |
| `--model NAME` | Required destination name. Use 1–48 lowercase letters, digits, hyphens, or underscores. The name `baseline` is reserved. |
| `--from MODEL[@REVISION]` | Source in clone mode. Use `baseline` by default, a model name for its latest revision, or an exact source such as `depth-lab@2`. |
| `--checkpoint full\|delta` | Checkpoint format. Default `full`. |
| `--episodes N` | Positive number of episodes in the direct session. Default 10. |
| `--checkpoint-every N` | Autosave interval in episodes. Default 10. Use `0` to save only at session end in direct mode. |
| `--models-dir DIR` | Override the default model checkpoint directory. Accepted by `learn` and `models`. `--memory-dir` is an alias. |
| `-h`, `--help` | Print learning usage. |

List the available models, then start from the shared visual baseline and save every five episodes. Continue the same model and save a self-contained snapshot at the end of the next session.

```sh
mantis-wgpu models

mantis-wgpu learn --mode clone --from baseline --model depth-lab \
  --checkpoint delta --episodes 20 --checkpoint-every 5

mantis-wgpu learn --mode continue --model depth-lab \
  --checkpoint full --episodes 10 --checkpoint-every 0
```

## Direct runs and flags

Running `mantis-wgpu` without arguments launches the GPU baseline directly. The default arena is the calibration room, with 48 ticks, PVS filtering enabled, and online LIF feedback off. Default output goes to `mantis-wgpu-results/` beside the workspace used to build the executable. A relative path passed with `--out` is resolved against the current working directory. The scripted controller defaults to the bundled corridor, CPU rendering, and a 65 × 33 sensor.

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
| `--palette PATH` | Load an optional 768-byte Quake RGB palette for the GPU renderer. Without one, embedded mip texture indices map to a grayscale ramp. |
| `--no-pvs` | Disable BSP potentially visible set filtering on the GPU renderer's draw path. Frustum culling still runs. |
| `--ticks N` | Run a positive integer number of fixed ticks, default 48. |
| `--out DIR` | Override the default sibling results directory for a direct run. Reusing a directory overwrites same-named results. Menu runs choose their own numbered directories. |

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

Run the original four-frame CPU diagnostic without the GPU feature. Its optional positional directory overrides the same sibling results default.

```sh
cargo run --release --locked -p mantis_lab --bin mantis_lab --no-default-features -- ../mantis-wgpu-results/cpu-diagnostic
```

The architecture, supported assets, and calibration benchmarks are described in the [GPU renderer guide](GPU_RENDERER.md).
