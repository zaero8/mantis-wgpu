# Mantis GPU renderer

The renderer produces a grayscale sensor frame from a Quake BSP29 world and an eye pose. It runs headless on Vulkan, using the LIF controller's wgpu device and queue. The baseline renders 513 × 257 pixels with a 512-pixel focal length. The 8,192-neuron controller samples a 129 × 65 grid.

## Scene preparation

`Scene::from_bsp29` validates the rendering lumps and converts model 0 into an indexed triangle mesh in EVO Y-up coordinates. The CPU uses separate BSP point and body hulls for reference depth and collision.

| Input | Treatment |
| --- | --- |
| Base textures | Embedded mip levels converted to luminance using a 768-byte RGB palette or the grayscale ramp |
| Lightmaps | First baked style packed into 1,024 × 1,024 atlas pages with one-texel borders |
| Missing material or lightmap | Flat grayscale material or a white lightmap texel |
| Sky and liquids | Opaque surfaces |
| Imported inline models | Omitted from rendering and collision only when `--world-only` is set |

The shader multiplies base luminance by lightmap luminance. The calibration fixture uses a procedural wall pattern shared with the CPU reference. Its raster BSP adds six renderable faces to the point and clip geometry used by the CPU fixture.

## Visibility and draw submission

The CPU caches the candidate surfaces selected by the camera leaf's PVS. Missing or unusable visibility data falls back to all world surfaces. The `--no-pvs` option selects the same fallback. Frustum culling still applies. Contiguous ranges with the same material and lightmap page are merged into indexed draws.

The render pass writes to an `R8Unorm` texture. A private `Depth24Plus` attachment resolves visibility inside the pass. The supervisor obtains reference depth from a CPU center-ray query.

## Observation and controller exchange

```mermaid
flowchart TD
    State["Committed world state"] --> Raster["Grayscale raster"]
    State --> Reference["CPU reference depth"]
    Raster --> Controller["LIF controller"]
    History["Previous image and achieved motion"] --> Controller
    Controller --> Step["Validate intention and advance world"]
    Step --> Log["Trial and prediction logs"]
    Reference --> Log
```

The observation starts with a 32-byte sensor header containing the tick, image dimensions, achieved translation, and yaw change. Two inverse-depth bounds follow the header. The current and previous frames occupy alternating texture slots. The CPU renderer can supply the same grayscale input by upload.

The GPU records rasterization, feature extraction, LIF integration, and intention readout in one queue submission. The host reads a 32-byte result with the tick, intention, inverse-depth readout, and status. It validates the tick before advancing the world. Full images are copied for the start and final screenshots outside the timed loop.

`RasterRenderer::record` records one view into a supplied texture. `LifGpu::exchange_raster` coordinates the render, neural passes, and readback. A device-local `LifCheckpoint` holds the previous image, neural state, and motor phase for a compatible world snapshot. A weight update or scene replacement invalidates that snapshot. Disk checkpoints store the trained readout and episode-level metadata.

## Training and moving geometry

The CPU supplies a depth label for eligible feedback. WGSL applies the normalized update, and readout weights stay in VRAM between episodes. Starting a new episode resets transient state.

The moving hall translates one textured panel at probe boundaries. The renderer validates its X bounds against the collision brush. The CPU prepares matching point and body hulls for all five offsets. Both images and their reference label use the same offset. The GPU retains the panel's texture coordinates and includes its faces among the visibility candidates.

## Historical calibration benchmark

These measurements used a 48-tick, six-face calibration room on an AMD Radeon RX 580 with RADV Vulkan, before version 0.2.4. The runs averaged one draw and about 8.7 submitted triangles per tick.

| Sensor | LIF neurons | Raster and controller exchange | Full loop |
| --- | ---: | ---: | ---: |
| 129 × 65 | 384 | 0.594 ms | 0.600 ms |
| 513 × 257 | 384 | 0.676 ms | 0.682 ms |
| 513 × 257 | 8,192 | 0.281 ms | 0.285 ms |

Exchange time includes CPU draw preparation and the readback wait. Full-loop time also includes simulation, reference queries, and journal writes. Both exclude startup and screenshots. The populations were measured on different builds, so the table records historical throughput for each configuration.

The 8,192-neuron calibration fit reported 13.00 map units of MAE on 144 answered synthetic pairs. A recorded live trial stopped at an actual distance of 20 map units with zero blocked forward commands. The controller's advance threshold applies to estimated depth and is 32 map units.

## Verification

```sh
cargo test --release --locked -p mantis_lab --test raster_vulkan -- --ignored
```

The tests compare CPU and GPU calibration images, exercise baked lighting, and verify the high-resolution raster and LIF path. See the [CLI reference](CLI.md) for renderer flags and run outputs.
