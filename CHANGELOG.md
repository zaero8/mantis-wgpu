# Changelog

## 0.2.6

- Added executable-relative data storage, revision listing, read-only baseline inspection, and full checkpoint export.
- Added format 3 training checkpoints and exact resume. Formats 1 and 2 remain readable.
- Added direct trials with stored checkpoints, separate default result directories, and completion markers.
- Exposed typed hall reports and added a reversed-motion control. The terminal menu now exposes probe step, evaluation controls, and exact resume.
- Added workflow tests for portable startup, resume, pinned trials, and export.

[Release notes and upgrade instructions](documentation/RELEASE_0.2.6.md)

## 0.2.4

- Added median and inverse-depth errors, coverage, fallback MAE, depth bands, configurable lateral steps, and evaluation controls.
- Bounded the normalized LMS rate and rejected readouts beyond the sensor range.
- Added writer locking, Unix interruption handling, and recovery saves after eligible training failures.
- Added format 2 checkpoints with weight fingerprints and training metadata, plus baseline pinning on evaluation.
- Added checkpoint inspection, explicit hall probe offsets, adapter selection, stricter input validation, and moving-face bounds checks.

## 0.2.3

- Added static and moving-brush training halls with independent evaluation fixtures.
- Added frozen-revision evaluation, per-probe CSV output, and a configurable learning rate.

## 0.2.2

- Added persistent LIF training with clone and continue modes, full and delta checkpoints, and model discovery.
- Added autosave intervals and manual saves in the terminal menu.
