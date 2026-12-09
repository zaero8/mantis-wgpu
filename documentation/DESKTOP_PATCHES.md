# Desktop preparation patch log

Apply the series in order to the Mantis 0.2.4 source snapshot. The source archive has workspace version 0.2.4. Each patch updates this log. From a clean checkout of that snapshot, pass the unpacked patch files to Git in filename order.

```sh
git am /path/to/mantis-patches/000*.patch
```

## 01 — Resolve portable runtime paths

The default root is `mantis-data/` beside the executable. The terminal menu creates it on its normal startup path. Writing commands also create their output directories as needed. Models and results live under the same root. Explicit paths and `MANTIS_DATA_DIR` remain available. Legacy stores are selected explicitly so the app cannot silently write to a different folder based on the launch directory.

Checks to run on a build host include opening the menu from two working directories, passing an explicit data root, and inspecting a previously saved store by path.

## 02 — Expose checkpoint storage and keep inspection read-only

The existing checkpoint codec and store are available through the library. The CLI can list every numbered revision with `models --revisions`, including usable older revisions below a damaged head. Baseline inspection and evaluation fit the unpinned baseline in memory. Cloning still pins the shared parent as a separate checkpoint.

Checks to run on a build host include inspecting a baseline under an empty or read-only model root and listing a known good revision next to a deliberately corrupted head.

## 03 — Persist exact resume state

Format 3 saves the arena, learning rate, and next hall cursor in the same publication as the weights. The checkpoint checksum covers the metadata and the encoded payload, and the weight fingerprint still verifies reconstructed weights. Older checkpoint formats remain readable. CLI `resume` uses the saved settings from the current head. CLI `continue` still allows a new recipe.

Added codec tests for a format 3 delta over a format 1 parent and a corrupted header, plus the probe 100 to 110 and wraparound cases. Run the Vulkan train-save-resume workflow on a build host to verify the full path.

## 04 — Run a saved revision and keep trial outputs separate

Direct LIF trials accept `--model NAME[@REVISION]` at the checkpoint profile. The trial records the resolved revision and fingerprint. Runs use numbered directories by default and reject an explicit directory with existing trial output. A completion marker distinguishes finished trials from partial output.

Verify on a build host that the trial fingerprint matches `models --show`, that the 513 × 257 and 8,192 requirements are enforced, and that a failed or pre-existing output cannot look like the result of a new successful run.

## 05 — Return structured hall evaluation data

The library takes typed hall evaluation settings and returns per-probe data, overall and depth-band metrics, and adapter info. The CLI formats its existing CSV and summary from that report. The new `reversed-motion` control flips the sensor's lateral-motion sign while keeping the simulation move, frame pair, and reference depth fixed. Its CSV includes the supplied motion. The existing `no-motion` gate check remains available.

The metric test now runs against the library aggregation. On a Vulkan host, compare the normal, no-motion, and reversed-motion rows for the same pinned revision and verify that only the reported motion input changes in the reversed-motion control.

## 06 — Export a revision without its delta chain

The library can publish a self-contained full checkpoint in a second store. `models --export-full NAME[@REVISION] --export-to DIR` uses that operation. The copy preserves the original identity, source recipe, historical parent, and any resume metadata. It can be loaded without the original parent. Existing target revisions are left intact by no-overwrite publication.

Added a regression test that opens a format 3 delta exported into an otherwise empty store and checks its reconstructed weights, provenance, and resume state.

## 07 — Connect the menu and record release checks

The learning menu exposes exact resume. The evaluation menu accepts probe step and control and marks its CSV complete after a successful write. The CLI tests cover executable-relative startup and read-only catalog listing. The Vulkan test covers train, save, resume, pinned trial, and full export with the same fingerprint.

Run these on a native build host.

```sh
cargo +1.88.0 check --workspace --all-targets --locked
cargo test --workspace --locked
cargo test -p mantis_lab --no-default-features --locked
cargo test -p mantis_lab --test pipeline_cli --locked -- --ignored
```

Patch preparation verified clean sequential application and whitespace. Cargo and Vulkan execution were unavailable in the preparation environment.

## 08 — Release 0.2.6

Set the workspace and all four local lockfile package versions to 0.2.6. Update the README and CLI and renderer guides. The [release notes](RELEASE_0.2.6.md) cover the portable layout, upgrade process, checkpoint compatibility, and verification.

The maintainer reported successful release-mode `cargo run` and `cargo build` after applying patches 01–07. Patch 08 updates package metadata and documentation. Its locked rebuild and version output are still part of the release checks.

## Remaining work before the desktop release

Training and trial orchestration still need typed library entry points. The per-job cancellation and episode rollback work, Windows console and writer-lock parity, dependency-aware maintenance and editable model metadata, versioned run manifests, persisted desktop settings and logs, and the packaged GUI remain separate work. The added motion control covers the input ablation. The additional held-out panels and renderer controls in the repair plan still need validation fixtures.
