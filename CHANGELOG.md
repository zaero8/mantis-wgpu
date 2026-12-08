# Changelog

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
