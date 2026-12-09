# Mantis 0.2.6 implementation record

| Patch | Change |
| --- | --- |
| 01 | Resolve the runtime root beside the executable and retain explicit data-path overrides. |
| 02 | Expose the model store, list stored revisions, and fit an unpinned baseline in memory for inspection. |
| 03 | Store the arena, learning rate, and next probe in format 3 checkpoints. |
| 04 | Load an exact checkpoint in ordinary LIF trials and isolate trial outputs. |
| 05 | Return typed hall reports and add the reversed-motion control. |
| 06 | Export any readable revision as a self-contained full checkpoint. |
| 07 | Expose resume and evaluation controls in the terminal menu and add workflow tests. |
| 08 | Set the workspace and lockfile to 0.2.6 and document the release. |

## Verification coverage

The workspace tests cover mixed checkpoint formats, writer exclusion, corrupt headers, portable data paths, and read-only model listing. The Vulkan workflow tests cover training, evaluation, exact resume, trial provenance, and export by weight fingerprint.

[Release notes and verification commands](RELEASE_0.2.6.md) · [CLI reference](CLI.md)
