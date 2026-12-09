# Changelog

## 0.2.6

- Put models and results under `mantis-data/` beside the executable by default. Keep explicit directory overrides for existing workflows.
- Add revision browsing and full checkpoint export. Inspection and evaluation fit an unpinned baseline in memory. Cloning pins the baseline as a separate checkpoint.
- Write format 3 training checkpoints with a checksum, effective arena and learning rate, and the next hall probe. Add exact resume to the CLI and terminal menu. Keep reading format 1 and 2 checkpoints.
- Let ordinary LIF trials load a saved revision. Record its identity and fingerprint, isolate default trial outputs, and mark completed runs.
- Expose typed hall evaluation in the library. Add the reversed-motion control and let the terminal menu choose the evaluation step and control.
- Add workflow checks for executable-relative startup, resume, a pinned trial, and portable export.

See the [0.2.6 release notes](documentation/RELEASE_0.2.6.md) for upgrade instructions, checkpoint compatibility, and verification status.

## 0.2.4

- Expanded hall evaluation with median absolute error, inverse-depth MAE, coverage, and fallback MAE across all probes. Added depth bands, configurable lateral steps, and no-motion and shuffled-frame controls.
- Marked estimates beyond the sensor range as invalid readouts. Limited normalized LMS learning rates to the open interval from 0 to 2 and added a warning above 1.
- Added a writer lock per model, a checkpoint on Ctrl-C during active training on Unix, and recovery saves after training errors when the weights correspond to completed episodes.
- Added format 2 `.mck` checkpoints with weight fingerprints and training settings. Existing format 1 checkpoints remain readable and can serve as delta parents. Evaluation now pins the built-in `baseline@1` on first use.
- Added `models --show NAME[@REVISION]` for checkpoint details and `learn --probe-start N` for aligned hall runs. The menu now lists and evaluates models and accepts a custom learning rate.
- Added runtime output and model locations, explicit Vulkan adapter selection, a warning for CPU Vulkan devices, stricter input validation, and a check that moving faces match the collision brush's X bounds.
- Added tests for corrupted checkpoints, competing writers, mixed checkpoint formats, and a Vulkan train, save, reload, and evaluation run.

## 0.2.3

- Added a static BSP29 training hall with 216 scripted depth probes and a separate held-out hall with 48 probes.
- Added a moving-brush mode with five panel poses, 1,080 training probes, and 240 held-out probes. Collision, rendering, and depth labels use the same panel pose for both frames of each probe.
- Added `eval` for frozen model revisions. It exports per-probe CSV and reports mean absolute error and prediction coverage. Moving-hall evaluation also records the brush offset.
- Added `learn --learning-rate` and report the effective rate when training starts. Defaults are 0.016 for either hall and 0.08 for calibration.
- Added hall selection to the Learning menu and documented how to train and compare named Visor checkpoints.

## 0.2.2

- Added persistent LIF training with clone and continue modes and full or delta checkpoints.
- Added model discovery and selection from the sibling `models/` directory and a `models` listing command.
- Added episode-based autosaves and manual batch saves in the terminal menu.
