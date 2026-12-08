# Project Mantis 0.2.4 GPU renderer

The Mantis GPU renderer turns a Quake BSP29 scene and an eye pose into a grayscale sensor frame. It runs headless on the same wgpu device and queue as the WGSL LIF controller. The default experiment renders **513 × 257** pixels at a focal length of **512 pixels** and uses **8,192 LIF neurons**. That controller samples a **129 × 65** grid from the resulting image.

## Run it

From the workspace root, open the terminal menu.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu -- menu
```

Select **Run GPU baseline** for the 48-tick calibration room or **Run CPU reference** to compare the same experiment with the CPU ray renderer. The menu creates numbered output directories in the workspace's sibling `mantis-wgpu-results/`. The custom run lets you change the sensor, population, and map.

The same GPU baseline is available as a direct command.

```sh
cargo run --release --locked -p mantis_lab --bin mantis-wgpu
```

For a compact GPU input with the same angular sample locations as the default LIF population, pass `--sensor 129x65`. See the [CLI reference](CLI.md) for all flags and defaults.

The renderer uses Vulkan. Set `WGPU_ADAPTER_NAME` to a case-insensitive substring such as `RX 580` to select an adapter explicitly. An unmatched name reports the available adapter names. Mantis warns when the selected adapter is a CPU device.

This command loads a static world from an extracted BSP29 map.

```sh
cargo run --release -p mantis_lab --bin mantis-wgpu -- \
  --controller lif --renderer gpu --map /path/to/map.bsp \
  --palette /path/to/gfx/palette.lmp --out ../mantis-wgpu-results/raster-map
```

The palette is optional and, when supplied, must be a 768-byte Quake RGB palette. Without it, embedded mip texture indices use a grayscale ramp. `--world-only` explicitly omits inline brush models from rendering and collision. Use it when the world geometry alone is a valid test scene. If the map lacks a usable player start, use `--spawn X Y Z YAW_DEG` in EVO's Y-up coordinates.

## Scene preparation

1. **Decode the static world.** The loader reads the model 0 face range and validates the render lumps. It reconstructs polygons from signed surfedges, triangulates the convex faces, and converts positions from Quake coordinates to the same Y-up convention used by the CPU world. Collision and supervisor depth queries use their own BSP point and body hulls.
2. **Prepare materials and lighting.** Base UVs come from the BSP texture axes and offsets. The loader converts the embedded mip levels to luminance and uploads them as sampled textures. Missing texture data uses a flat grayscale material. The first baked lightmap style is packed into 1,024 × 1,024 grayscale atlas pages with replicated one-texel borders. Faces without a lightmap sample a white texel. The baked-light shader multiplies base luminance by lightmap luminance.
3. **Upload once per map.** The renderer uploads the indexed triangle mesh, base textures, and lightmap pages. Index ranges are ordered by material and lightmap page. Each surface keeps its face ID, index range, and bounding sphere for visibility and batching.

Calibration uses a shader-generated wall pattern shared with the CPU reference. The fixture generator, `tools/build_raster_fixture.py`, adds six renderable faces to the original calibration room and preserves the point and clip geometry. The GPU path needs renderable faces. The CPU ray renderer can still use the original face-free calibration and corridor BSPs.

## Visibility and drawing

The camera's BSP leaf selects a potentially visible set (PVS). The CPU decompresses the leaf's PVS row when the camera changes leaves and caches the resulting list of visible surfaces. Faces referenced by multiple leaves appear once. Missing or unusable visibility data falls back to all world surfaces. Pass `--no-pvs` to force that path during a comparison.

Each observation culls candidate surfaces against the camera frustum. Contiguous visible index ranges with the same material and lightmap page are merged into direct indexed draws. This keeps static geometry resident and reduces per-view submission work. The current path uses CPU visibility and draw preparation.

The render pass writes one luminance channel to an `R8Unorm` texture. A private `Depth24Plus` attachment resolves which surface is visible and is discarded after the pass. It serves only the rasterizer. The supervisor's reference depth comes from an independent CPU query.

## Tick and data flow

```mermaid
flowchart TD
    State["CPU world snapshot"] --> View["wgpu raster pass"]
    State --> Eval["CPU depth evaluator"]
    View --> Lif["WGSL LIF passes"]
    History["Previous image and achieved motion"] --> Lif
    Lif --> Step["CPU validation and world step"]
    Eval --> Logs["Trial and prediction logs"]
    Step --> Logs
```

The lab takes the eye pose from the committed world snapshot and uploads a camera uniform to the renderer. The LIF observation buffer starts with the 32-byte sensor header containing the tick, image dimensions, achieved forward, up, and sideways displacement, and yaw change. The host appends two inverse-depth bounds for the WGSL readout. The other sensory inputs are the current and previous grayscale textures.

The raster pass, feature extraction, LIF integration, and intention readout are recorded in order for one queue submission. The two image slots alternate between current and previous. The CPU renderer uses the same controller interface by uploading grayscale pixels into the current slot. On the GPU path the raster pass writes that slot directly.

The host reads a **32-byte result** each tick. It contains the tick-bound intention, inverse-depth readout, and status. The host converts a valid readout to an estimated distance. For a valid motion probe with spikes, an out-of-range or nonfinite readout produces an invalid-readout status. The CLI copies full image data for its start and final PGM screenshots, outside the timed tick loop. The host validates the returned tick before advancing physics. A readback error ends the trial before applying that tick's intention.

The LIF API can save device-local checkpoints for sibling trials. A device-local checkpoint stores the latest image, neuron state, and motor phase. Restore it alongside the corresponding CPU world snapshot. A weight update or replacement raster scene invalidates earlier device-local checkpoints.

## Learning and model saves

Learning in the calibration room and the two hall modes uses the same raster and WGSL passes as a regular GPU trial. The CPU supervisor scores depth and sends a normalized residual for a valid probe. The update runs on the shared wgpu queue, and the readout weights stay in VRAM across episodes.

The moving hall designates one panel's world-model faces for scripted translation and verifies that their X bounds match the collision brush. It loads the raster scene once and applies the committed offset in frustum culling and vertex projection. The faces retain their baked texture coordinates and remain candidates even when the static PVS changes. The CPU prepares the exact point and body hulls for the same five poses at session startup. Each episode selects one pose for collision, labeling, and both camera observations.

At a model save, Mantis copies the readout weights to the host and writes a full or delta `.mck` checkpoint. A resumed session uploads the saved readout and starts a new episode with fresh image history, neuron state, and motor phase. The [CLI reference](CLI.md#learning-sessions) covers model selection, storage, and save intervals.

## Measured on the RX 580

These 48-tick calibration-room measurements come from builds before 0.2.4 on an AMD Radeon RX 580 with RADV Vulkan. The room has six world faces. The runs averaged one draw and about 8.7 submitted triangles per tick.

| Sensor | LIF neurons | Raster + controller exchange | Full loop |
| --- | ---: | ---: | ---: |
| 129 × 65 | 384 | 0.594 ms | 0.600 ms |
| 513 × 257 | 384 | 0.676 ms | 0.682 ms |
| 513 × 257 | 8,192 | 0.281 ms | 0.285 ms |

The combined exchange includes raster preparation, GPU execution, and the controller readback wait. The full loop also includes CPU simulation, supervisor queries, and journal writes. Calibration startup and PGM capture are outside those measurements. The 384- and 8,192-neuron timings came from different builds. The table records the observed runs and leaves the isolated cost of changing neuron count unresolved. Larger maps should be measured on a fixed camera path before making throughput estimates.

When investigating performance, first compare the **full loop**, **raster + controller exchange**, and **draw and triangle counts**. Use the same executable, map, population, tick count, and output settings when changing resolution. Use `--no-pvs` to evaluate how much the map's visibility data reduces the candidate set.

## Compatibility and extension points

| Area | Current implementation |
| --- | --- |
| Maps | Extracted BSP29, static world model, authored spawn or explicit pose |
| Textures and light | Embedded mip textures, optional external RGB palette, first baked lightmap style |
| Sky and liquids | Opaque material rendering |
| Brush models | The moving hall translates one scripted panel at probe boundaries. For imported BSP29 maps, `--world-only` omits inline brush models. |
| Asset and format extensions | PAK loading, model formats such as MDL, BSP2, and dynamic light styles remain future work. |
| GPU scaling | Direct indexed draws are the baseline. GPU culling and indirect submission are candidates when profiles show a world-geometry or submission bottleneck. |

The implementation spans three entry points. `Scene::from_bsp29` in `crates/mantis_wgpu_renderer/src/bsp.rs` prepares render data. `RasterRenderer::record` in `crates/mantis_wgpu_renderer/src/lib.rs` records one view into a caller-provided texture. `LifGpu::exchange_raster` in `crates/mantis_lab/src/lif_gpu.rs` orders that pass with the neural passes and handles readback. The current camera uniform and depth attachment are reused, so each renderer records one view per submission.

## Verify the renderer

```sh
cargo test --release --locked --workspace
cargo test --release --locked -p mantis_lab --test raster_vulkan -- --ignored
```

The Vulkan tests compare CPU and GPU calibration images at the same poses, exercise baked-light shading, and check that a 513 × 257 raster frame drives the 8,192-neuron controller. The recorded baseline's start and final PGM frames agreed with the numerical wall reference within one grayscale level per pixel. The trial logs also confirm that the controller stopped at 20 map units without blocked forward movement.
