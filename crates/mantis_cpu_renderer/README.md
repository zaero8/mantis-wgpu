# Project Mantis CPU renderer

A dependency-free Rust library for headless luminance capture. It returns one raw, row-major grayscale frame per viewpoint. The engine supplies the scene and committed eye pose. The runner can query the same scene separately for scoring depth.

## Release build

From this crate's directory, with Rust 1.70 or newer and a native linker

```sh
cargo build --release --offline --lib
cargo test --release --offline
cargo run --release --offline --example sensor -- frames
```

The example writes four 65 × 33 grayscale PGM files to `frames/`. The original bundled fixture represents one wall at axial depth 64 map units. With a focal length of 64 pixels and a lateral step of four map units, a wall feature moves four pixels between the monocular views. The tests check that projection, optional stereo, and frame publication after a query failure.

## Call it from the engine

For sibling engine and renderer directories, add this to the engine's `Cargo.toml`. Adjust the path if you place the renderer elsewhere.

```toml
[dependencies]
mantis_cpu_renderer = { path = "../mantis_cpu_renderer" }
```

Build the engine using its own Cargo release profile. In a Cargo workspace, put any profile overrides in the workspace root.

Keep the capture path generic over `SensorRenderer`. Choose the CPU backend where the engine binds the prepared scene.

```rust
use mantis_cpu_renderer::{Camera, CpuRenderer, GrayFrame, Raycaster, RenderError, SensorRenderer, Vec3};

fn capture<R: SensorRenderer>(
    renderer: &mut R,
    committed_eye: Camera,
    frame: &mut GrayFrame,
) -> Result<(), R::Error> {
    renderer.render_into(committed_eye, frame)
}

fn bind_cpu_renderer<T: Raycaster, S: Fn(Vec3) -> u8>(
    world_query: T,
    sample_luminance: S,
) -> Result<CpuRenderer<T, S>, RenderError> {
    CpuRenderer::new(world_query, sample_luminance, 128.0, 0)
}
```

- Construct a `GrayFrame::new([width, height])` once per output. Each capture supplies a `Camera` from the committed eye pose. The CPU backend reuses a staging buffer and publishes the output only after success. The engine hands off `frame.pixels()`, width, and height after capture succeeds.
- Adapt the engine's static point query to `Raycaster`. A query takes a normalized, bounded `Ray` and returns the nearest hit distance in map units, a miss, or an error. The standalone `BspWorld` adapter is available for fixtures. It validates model 0, headnode 0, supports solid and empty leaves, and rejects inline models.
- Supply positions in EVO's Y-up coordinates. The BSP adapter converts Quake axes as `(x, y, z) → (x, z, −y)`. The image samples pixel centers, with focal length in pixels. Set the render range to include every target used in the trial.
- For stereo, derive both views with `Camera::stereo_pair`, capture them against the same committed scene, and hand off the pair after both captures succeed. Keep camera pose and hit data on the engine side. The learner receives luminance and any separately chosen self-motion inputs.
- A later renderer can implement `SensorRenderer` using the same camera and grayscale frame types. The engine's capture call stays the same when it selects a different backend.

The demo uses a point-query fixture. Run live trials with the main engine's checked spawn, body motion, and collision.

## Reference

id Software's [WinQuake source](https://github.com/id-Software/Quake/tree/master/WinQuake) includes a world pass and edge scan in [r_main.c](https://github.com/id-Software/Quake/blob/master/WinQuake/r_main.c). It is a reference for a future rasterizer. This crate implements independent BSP segment sampling.
