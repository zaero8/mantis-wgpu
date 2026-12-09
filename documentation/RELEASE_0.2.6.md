# Mantis 0.2.6 release notes

Mantis 0.2.6 is a native terminal release. It adds portable model storage, exact training resume, trials with stored weights, and full checkpoint export. The GPU baseline uses the 513 × 257 sensor and 8,192 LIF neurons.

## Changes

| Area | 0.2.6 behavior |
| --- | --- |
| Data location | The terminal menu creates `mantis-data/` beside the executable. Models and results occupy separate subdirectories. |
| Model inspection | `models --revisions` lists stored revisions and their availability. The baseline is fitted in memory for inspection or evaluation until a clone pins it. |
| Training | Format 3 stores the arena, learning rate, and next probe. `learn --mode resume` restores them from the latest revision. |
| Direct trials | `--model NAME@REVISION` loads the selected checkpoint. The result records the revision and fingerprint and marks successful completion. |
| Evaluation | The library returns typed per-probe data and summary metrics. The menu exposes probe step and controls, including reversed lateral motion. |
| Export | `models --export-full` writes a self-contained revision to a second model store. |

## Upgrading

Cargo places the release executable in `../mantis-wgpu-target/release/`. Run `mantis-wgpu --version` to check for `0.2.6`, or open `mantis-wgpu menu` to use the terminal interface.

Mantis can open an earlier store with `--models-dir DIR`. To migrate to the portable layout, copy the full model tree into an empty `mantis-data/models/` and keep the original subdirectory names. Deltas may have parents in other model directories. Full export is the portable option for a single revision.

## Checkpoint compatibility

| Format | Support |
| --- | --- |
| 1 | Readable for loading and as a delta parent |
| 2 | Readable for loading and as a delta parent, with legacy provenance and a weight fingerprint |
| 3 | Current training format, with resume settings and a checkpoint checksum |

Use `continue` with explicit settings for formats 1 and 2. Format 3 readers can restore the saved settings with `resume`. Format 3 remains format 3 when exported as a full snapshot. Earlier executables require support for that format to open it.

## Verification

```sh
cargo build --release --locked -p mantis_lab --bin mantis-wgpu
cargo test --release --locked --workspace
cargo test --release --locked -p mantis_lab --test pipeline_cli -- --ignored
```

The ignored pipeline tests require Vulkan. They cover training, evaluation, exact resume, a pinned trial, and export with the same weight fingerprint.

[CLI reference](CLI.md) · [Renderer guide](GPU_RENDERER.md) · [Implementation record](DESKTOP_PATCHES.md)
