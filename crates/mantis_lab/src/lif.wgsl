// The host supplies the observation header separately from the luma textures.
const BASELINE_NEURONS: u32 = 384u;
override BODY_CHANNELS: u32 = 6u;
const LANES: u32 = 64u;
const LEAK: f32 = 0.6592406;
const TRACE_LEAK: f32 = 0.70;
const GAIN: f32 = 5.0;

@group(0) @binding(0) var<storage, read> observation: array<u32>;
@group(0) @binding(1) var previous_frame: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> control: array<u32>;
@group(0) @binding(3) var<storage, read_write> features: array<f32>;
@group(0) @binding(4) var<storage, read_write> cells: array<f32>;
@group(0) @binding(5) var<storage, read_write> weights: array<f32>;
@group(0) @binding(6) var<storage, read_write> output: array<u32>;
@group(0) @binding(7) var<storage, read> feedback: array<f32>;
@group(0) @binding(8) var<storage, read> tiles: array<vec4<u32>>;
@group(0) @binding(9) var<storage, read_write> partials: array<vec4<f32>>;
@group(0) @binding(10) var current_frame: texture_2d<f32>;

var<workgroup> reduction: array<vec3<f32>, LANES>;

// The caller runs on every invocation in the workgroup.
fn sum_workgroup(lane: u32, value: vec3<f32>) -> vec3<f32> {
    reduction[lane] = value;
    workgroupBarrier();
    for (var step = LANES / 2u; step > 0u; step /= 2u) {
        if lane < step {
            reduction[lane] += reduction[lane + step];
        }
        workgroupBarrier();
    }
    return reduction[0];
}

fn signed_luma(value: f32) -> f32 {
    return round(value * 255.0) * (2.0 / 255.0) - 1.0;
}

@compute @workgroup_size(LANES)
fn sense(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let detector_count = 4u * arrayLength(&tiles);
    let motion_count = 2u * detector_count;
    if i < detector_count {
        let tile = tiles[i / 4u];
        let scale = control[1];
        let stride = control[2];
        let offset = (1u << (i % 4u)) * scale;
        var direction = 0.0;
        var energy = 0.0;
        if control[0] != 0u {
            for (var yy = 0u; yy < tile.w; yy += 1u) {
                for (var xx = 0u; xx < tile.z; xx += 1u) {
                    let a = vec2<i32>(i32(tile.x + xx * stride), i32(tile.y + yy * stride));
                    let b = a + vec2<i32>(i32(offset), 0);
                    let p = signed_luma(textureLoad(previous_frame, a, 0).r);
                    let q = signed_luma(textureLoad(previous_frame, b, 0).r);
                    let r = signed_luma(textureLoad(current_frame, a, 0).r);
                    let s = signed_luma(textureLoad(current_frame, b, 0).r);
                    direction += p * s - q * r;
                    energy += p * p + q * q + r * r + s * s;
                }
            }
        }
        // Scale the contrast floor by the number of pooled receptor pairs.
        let count = tile.z * tile.w;
        // The 144-sample detector uses the same fixed contrast floor as Rust.
        let contrast_floor = select(0.02 * f32(count), 2.88, count == 144u);
        let score = clamp(direction / (contrast_floor + 0.25 * energy), -1.0, 1.0);
        features[2u * i] = max(score, 0.0);
        features[2u * i + 1u] = max(-score, 0.0);
    } else if i == detector_count {
        let forward = bitcast<f32>(observation[4]);
        let up = bitcast<f32>(observation[5]);
        let right = bitcast<f32>(observation[6]);
        let yaw = bitcast<f32>(observation[7]);
        let valid = control[0] != 0u && abs(right) >= 0.75 && abs(right) <= 7.5
            && abs(forward) <= 0.10 && abs(up) <= 0.10 && abs(yaw) <= 0.005;
        for (var j = 0u; j < BODY_CHANNELS; j += 1u) {
            let center = bitcast<f32>(control[3u + j]);
            features[motion_count + j] = select(0.0, max(0.0, 1.0 - abs(right - center) / 3.0), valid);
        }
        features[motion_count + BODY_CHANNELS] = select(select(0.0, 1.0, valid), -1.0, control[0] == 0u);
    }
}

@compute @workgroup_size(LANES)
fn integrate(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(workgroup_id) group_id: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let neurons = arrayLength(&cells) / 3u;
    let motion_count = neurons / BODY_CHANNELS;
    let geometry = features[motion_count + BODY_CHANNELS];
    let i = gid.x;
    var terms = vec3<f32>(0.0);
    if i < neurons {
        let stimulus = GAIN * features[i / BODY_CHANNELS] * features[motion_count + i % BODY_CHANNELS];
        var voltage = cells[i];
        var trace = cells[neurons + i];
        var spikes = 0.0;
        for (var micro = 0u; micro < 4u; micro += 1u) {
            let next = LEAK * voltage + (1.0 - LEAK) * stimulus;
            let fired = geometry > 0.0 && next >= 1.0;
            let spike = select(0.0, 1.0, fired);
            voltage = select(next, 0.0, fired);
            trace = TRACE_LEAK * trace + (1.0 - TRACE_LEAK) * spike;
            spikes += spike;
        }
        cells[i] = voltage;
        cells[neurons + i] = trace;
        cells[2u * neurons + i] = spikes;
        terms = vec3<f32>(weights[i] * trace, trace * trace, spikes);
    }
    let sums = sum_workgroup(lane, terms);
    if lane == 0u {
        partials[group_id.x] = vec4<f32>(sums, geometry);
    }
}

@compute @workgroup_size(LANES)
fn decide(@builtin(local_invocation_index) lane: u32) {
    let neurons = arrayLength(&cells) / 3u;
    let count = arrayLength(&partials);
    var terms = vec3<f32>(0.0);
    for (var i = lane; i < count; i += LANES) {
        terms += partials[i].xyz;
    }
    let sums = sum_workgroup(lane, terms);
    if lane != 0u {
        return;
    }
    let bias = weights[neurons];
    var inverse_depth = bias + sums.x;
    var norm = 1.0 + sums.y;
    var spikes = sums.z;
    // Sequential accumulation preserves the 384-neuron reference output.
    if neurons == BASELINE_NEURONS {
        inverse_depth = bias;
        norm = 1.0;
        spikes = 0.0;
        for (var i = 0u; i < BASELINE_NEURONS; i += 1u) {
            let trace = cells[neurons + i];
            inverse_depth += weights[i] * trace;
            norm += trace * trace;
            spikes += cells[2u * neurons + i];
        }
    }
    let geometry = partials[0].w;
    // Status values: primed, invalid geometry, estimate, bad readout, silent.
    var status = 0u;
    if geometry < 0.0 {
        status = 0u;
    } else if geometry == 0.0 {
        status = 1u;
    } else if spikes == 0.0 {
        status = 4u;
    } else if inverse_depth >= bitcast<f32>(observation[8]) && inverse_depth <= bitcast<f32>(observation[9]) {
        status = 2u;
    } else {
        status = 3u;
    }

    // Alternate probe sides after advancing. One invalid probe may retry
    // the opposite side, then the controller holds if both are uninformative.
    let ready_right = 0u;
    let assess_right = 1u;
    let assess_left = 2u;
    let hold = 3u;
    let ready_left = 4u;
    let retry_right = 5u;
    let retry_left = 6u;
    var phase = output[7];
    var intention = 0u;
    if phase == ready_right {
        intention = 3u;
        phase = assess_right;
    } else if phase == ready_left {
        intention = 2u;
        phase = assess_left;
    } else if phase != hold {
        if status == 2u {
            if inverse_depth < 2.0 {
                // 64 / rho > 32 map units.
                intention = 1u;
                phase = select(ready_right, ready_left, phase == assess_right || phase == retry_right);
            } else {
                phase = hold;
            }
        } else if phase == assess_right {
            intention = 2u;
            phase = retry_left;
        } else if phase == assess_left {
            intention = 3u;
            phase = retry_right;
        } else {
            phase = hold;
        }
    }

    output[0] = observation[0];
    output[1] = observation[1];
    output[2] = intention;
    output[3] = 0u;
    output[4] = bitcast<u32>(inverse_depth);
    output[5] = status;
    output[6] = bitcast<u32>(norm);
    output[7] = phase;
}

@compute @workgroup_size(LANES)
fn learn(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let neurons = arrayLength(&cells) / 3u;
    if i < neurons {
        weights[i] += feedback[0] * cells[neurons + i];
    } else if i == neurons {
        weights[i] += feedback[0];
    }
}
