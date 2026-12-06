# Project Mantis · BSP29 and wgpu controller pipeline

This workspace extends the earlier headless Aogera EVO port. It adds a native Vulkan/wgpu connection, a Rust controller stub, and a direct BSP29 map-loading path. The original calibration program and CPU renderer remain available.

## Run the corridor

Use a Rust toolchain with Cargo and a native linker. The workspace pins wgpu 27.0.1, which declares Rust 1.88 as its minimum. The first Cargo build fetches wgpu and its dependencies. The GPU executable needs a working Vulkan implementation.

```sh
cargo test --release --workspace
cargo run --release -p mantis_lab --bin mantis_pipeline -- --out corridor_frames
```

The executable prints the actual adapter, backend, and device type. It uses the bundled corridor for 48 fixed ticks and writes `start.pgm`, `final.pgm`, and `trial.csv`. The CSV records the originating and completed tick, the intention, achieved body-relative movement, and the CPU evaluator's center-ray depth. The scripted controller walks forward with periodic strafes and waits. This exercises command transport and collision before adding a neural shader.

The original four-frame calibration still runs with the old command. It can also run without GPU initialization.

```sh
cargo run --release -p mantis_lab -- frames
```

## Load an existing map

```sh
cargo run --release -p mantis_lab --bin mantis_pipeline -- --map /path/to/map.bsp --ticks 60 --out map_frames
```

Use an extracted BSP29 file. The loader locates a usable `info_player_start` and converts Quake coordinates to EVO's Y-up convention. If the map lacks a supported spawn, use `--spawn X Y Z YAW_DEG` in EVO coordinates. This is the hull-1 body origin, 24 map units above the feet. Spawn admission checks that the body origin is free. The CLI admits up to 64 MiB per map.

For a map with inline models, add `--world-only` if a deliberate world-model projection is suitable for the trial. That mode omits all inline submodels, including doors and brush entities, from both collision and imagery. The executable reports how many it omitted. By default the loader rejects such maps so a door or target cannot silently disappear. For a new experimental corridor, bake the solid targets into `worldspawn`.

The raw-world path supports BSP29 world hull 1, model 0's point tree, and spawn entities. Both point and body queries use solid occupancy. Liquid and sky contents receive no special physics or visual effects. Luminance is a world-anchored procedural pattern. PAK loading, classic texture/lightmap rendering, active inline movers, and articulated limb animation are outside this increment.

### Bundled corridor

The original fixture contains three thin, solid humanoid silhouettes built from boxes. The point tree describes the visible geometry and its compiled hull 1 includes the standing body clearance. The authoring script `tools/build_corridor.py` regenerates the file without external assets. This fixture supplies point and collision data for Mantis. To make ordinary editable map content, [ericw-tools qbsp](https://ericwa.github.io/ericw-tools/doc/qbsp.html) compiles Quake MAP source to BSP. Retain the compiled clip hulls.

## Execution and ownership

| Layer | Role |
| --- | --- |
| `mantis_world` | Reads the relevant BSP lumps once. Collision and point queries share decoded planes. It validates reachable roots and owns immutable geometry, spawn admission, the typed action catalog, and fixed-tick transitions. |
| `mantis_cpu_renderer` | The existing sensor library. It consumes a point-query adapter using its `Raycaster` API and publishes grayscale frames through `SensorRenderer`. |
| `mantis_lab` | Binds the sensor to the authoritative eye pose. It packages the frame, drives the wgpu exchange, decodes intentions, and keeps exact depth and world information on the supervisor path. The lab's `gpu-stub` feature is enabled by default. |

`mantis_pipeline` captures the initial view, exchanges a packet with wgpu, converts the validated intention to `Action`, and calls `Observer::advance`. At the next tick it sends the new view and the motion that actually produced it. The scripted intention is calculated in Rust. A real wgpu submission copies the intention and an input probe to a staging buffer. The host verifies the returned sensor header and first four luminance bytes, and rejects stale tick IDs and unknown intention codes before advancing. Two device sensor buffers retain the latest frame and its predecessor. The current one-tick exchange waits for a bounded readback and uses no WGSL shaders.

The sensor packet uses a 32-byte little-endian header, followed by 65 × 33 grayscale bytes and alignment padding. The header contains the observation tick as two little-endian u32 words, image dimensions, and four f32 values for achieved forward, up, right translation and yaw change. The initial packet uses zero motion. No BSP geometry, absolute pose, or reference depth is written to the sensor buffers.

A later WGSL backend can bind these slots as inputs and write a 16-byte intention packet with the source tick, a code, and a reserved word. `mantis_world` will still resolve the result as an ordinary typed action. The stub loops sequentially over one organism for this transport test.

## Source and verification

The loading and ownership model follows EVO 0.5.8 revision `8067f5e14281123416b1e82776ae284dc2ee591e`, especially `lib/engine/bsp29.ml`, `bsp29_entities.ml`, `bsp29_validation.ml`, `bsp29_sight.ml`, and the authored player-start path in `lib/game/content/authored_level.ml`. The file layout and hull numbering can be cross-checked against the [original Quake source](https://github.com/id-Software/Quake/tree/master/WinQuake). The GPU connection uses the published [wgpu release](https://docs.rs/crate/wgpu/27.0.1).

The included Rust checks cover authored starts, strict and world-only model admission, separate point and body hits, packet layout and intention validation. The earlier retained movement replays are still included. Independent Python checks reproduced the 650 movement reference ticks and verified that the corridor body stops at x = 63.96875 while point geometry begins at x = 80. Cargo was unavailable in the authoring environment. The Rust build and Vulkan execution need verification on the target machine.
