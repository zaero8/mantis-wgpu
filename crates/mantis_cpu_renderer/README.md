# Mantis CPU renderer

A dependency-free Rust library for headless grayscale capture. The renderer accepts a camera pose and a point-query interface, then publishes a row-major luminance frame. Reference depth queries belong to the caller.

## Example and tests

Run these commands from the workspace root.

```sh
cargo run --release --locked -p mantis_cpu_renderer --example sensor -- frames
cargo test --release --locked -p mantis_cpu_renderer
```

The example writes four 65 × 33 PGM frames. Its wall is at axial depth 64 map units. With a 64-pixel focal length and four units of lateral movement, the wall feature moves four pixels. Tests cover projection, stereo, and publication after failed queries.

## Integration

`SensorRenderer::render_into` captures into a reusable `GrayFrame`. The CPU implementation publishes the new pixels only after capture succeeds. Callers provide a `Raycaster` that returns the first hit distance, a miss, or an error for each bounded ray. The `BspWorld` adapter supports standalone BSP29 fixtures with solid and empty leaves in world model 0.

Camera positions use EVO Y-up coordinates. The BSP adapter converts Quake positions from `(x, y, z)` to `(x, z, −y)`. Image samples lie at pixel centers, and focal length is measured in pixels. `Camera::stereo_pair` derives two views from the same pose.

[WinQuake world rendering reference](https://github.com/id-Software/Quake/blob/master/WinQuake/r_main.c)
