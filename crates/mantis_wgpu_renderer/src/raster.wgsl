struct Camera {
    eye_range: vec4<f32>,
    forward_near: vec4<f32>,
    right_scale: vec4<f32>,
    up_scale: vec4<f32>,
    settings: vec4<f32>,
}

struct ScreenVertex {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) light_uv: vec2<f32>,
}

@group(0) @binding(0) var<uniform> camera: Camera;
@group(1) @binding(0) var base: texture_2d<f32>;
@group(1) @binding(1) var base_sampler: sampler;
@group(1) @binding(2) var lightmap: texture_2d<f32>;
@group(1) @binding(3) var light_sampler: sampler;

@vertex
fn project(
    @location(0) position: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) light_uv: vec2<f32>,
    @builtin(instance_index) instance: u32,
) -> ScreenVertex {
    let world = position + vec3<f32>(camera.settings.y * f32(instance), 0.0, 0.0);
    let point = world - camera.eye_range.xyz;
    let z = dot(point, camera.forward_near.xyz);
    let far = camera.eye_range.w;
    let near = camera.forward_near.w;
    let clip = vec4<f32>(
        dot(point, camera.right_scale.xyz) * camera.right_scale.w,
        dot(point, camera.up_scale.xyz) * camera.up_scale.w,
        (z - near) * (far / (far - near)), z,
    );
    return ScreenVertex(clip, world, uv, light_uv);
}

// Same deterministic stimulus as the CPU calibration arena.
fn cell(x: i32, y: i32, seed: u32) -> f32 {
    var h = (bitcast<u32>(x) * 0x9e3779b1u) ^ (bitcast<u32>(y) * 0x85ebca77u) ^ (seed * 0xc2b2ae3du);
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = (h ^ (h >> 15u)) * 0x846ca68bu;
    h ^= h >> 16u;
    return f32(h >> 24u) / 255.0;
}

fn texture_value(position: vec2<f32>, size: f32, seed: u32) -> f32 {
    let p = position / size;
    let i = vec2<i32>(floor(p));
    let uv = p - vec2<f32>(i);
    let a = cell(i.x, i.y, seed);
    let b = cell(i.x + 1, i.y, seed);
    let c = cell(i.x, i.y + 1, seed);
    let d = cell(i.x + 1, i.y + 1, seed);
    let row0 = a + (b - a) * uv.x;
    let row1 = c + (d - c) * uv.x;
    return row0 + (row1 - row0) * uv.y;
}

fn calibration_luma(point: vec3<f32>) -> f32 {
    let seed = 203u;
    let p = vec2<f32>(point.z + 0.31 * f32(seed), 46.03125 - point.y - 0.53 * f32(seed));
    let fine = texture_value(p, 2.25 + f32(seed % 5u) * 0.30, seed);
    let coarse = texture_value(p, 6.5 + f32(seed % 7u) * 0.50, seed ^ 0x491u);
    let contrast = 0.72 + f32(seed % 4u) * 0.08;
    return 0.5 + contrast * (0.65 * fine + 0.35 * coarse - 0.5);
}

@fragment
fn shade(input: ScreenVertex) -> @location(0) vec4<f32> {
    // Evaluate derivatives before the nonuniform range test.
    var luma: f32;
    if camera.settings.x == 0.0 {
        luma = textureSample(base, base_sampler, input.uv).r
             * textureSample(lightmap, light_sampler, input.light_uv).r;
    } else {
        luma = calibration_luma(input.world);
    }
    if distance(input.world, camera.eye_range.xyz) > camera.eye_range.w {
        discard;
    }
    return vec4<f32>(luma, 0.0, 0.0, 1.0);
}
