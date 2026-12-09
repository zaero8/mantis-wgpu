//! CPU reference and deterministic planar calibration for the first Mantis LIF bank.

use crate::controller::{ProtocolError, SensorResolution, PIXEL_BYTES};

pub const MOTION_FEATURES: usize = 64;
pub const BODY_CHANNELS: usize = 6;
pub const NEURONS: usize = MOTION_FEATURES * BODY_CHANNELS;
pub const WEIGHT_COUNT: usize = NEURONS + 1;
pub const REFERENCE_DEPTH: f32 = 64.0;
pub const DEFAULT_DEPTH_RANGE: f32 = 384.0;
pub(crate) const MAX_INVERSE_DEPTH: f32 = 1.0e8;
pub const LEARNING_RATE: f32 = 0.08;

pub fn valid_learning_rate(rate: f32) -> bool {
    rate.is_finite() && rate > 0.0 && rate < 2.0
}

pub(crate) fn bounded_depth(inverse_depth: f32, range: f32) -> Option<f32> {
    (inverse_depth >= REFERENCE_DEPTH / range && inverse_depth <= MAX_INVERSE_DEPTH)
        .then(|| (REFERENCE_DEPTH / inverse_depth).min(range))
}
const LEAK: f32 = 0.659_240_6;
const TRACE_LEAK: f32 = 0.70;
const CURRENT_GAIN: f32 = 5.0;
const OFFSETS: [usize; 4] = [1, 2, 4, 8];
const CHANNEL_CENTERS: [f32; BODY_CHANNELS] = [-6.0, -4.0, -2.0, 2.0, 4.0, 6.0];

pub type Weights = [f32; WEIGHT_COUNT];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Population {
    #[default]
    Baseline,
    Tiles16,
    Tiles32,
    Tiles128,
    Wide,
}

impl Population {
    fn grids(self) -> &'static [(u32, u32)] {
        match self {
            Self::Baseline => &[(4, 2)],
            Self::Tiles16 => &[(8, 2)],
            Self::Tiles32 => &[(8, 4)],
            Self::Tiles128 => &[(16, 8)],
            Self::Wide => &[(16, 8), (32, 16), (64, 32)],
        }
    }

    pub(crate) fn channel_centers(self) -> &'static [f32] {
        match self {
            Self::Tiles128 => &[-6.0, -4.0, -3.0, -2.0, 2.0, 3.0, 4.0, 6.0],
            Self::Baseline | Self::Tiles16 | Self::Tiles32 | Self::Wide => &CHANNEL_CENTERS,
        }
    }

    fn tile_count(self) -> usize {
        self.grids().iter().map(|&(x, y)| (x * y) as usize).sum()
    }

    pub fn neurons(self) -> usize {
        self.tile_count() * OFFSETS.len() * 2 * self.channel_centers().len()
    }

    pub fn supports(self, resolution: SensorResolution) -> bool {
        self != Self::Wide || resolution == SensorResolution::High
    }

    pub(crate) fn tiles(self, resolution: SensorResolution) -> Vec<[u32; 4]> {
        self.tiles_on(MotionGrid::sensor(resolution, self))
    }

    pub(crate) fn stride(self, resolution: SensorResolution) -> u32 {
        match self {
            Self::Wide => 2,
            Self::Baseline | Self::Tiles16 | Self::Tiles32 | Self::Tiles128 => resolution.motion_stride(),
        }
    }

    fn tiles_on(self, grid: MotionGrid) -> Vec<[u32; 4]> {
        let MotionGrid { scale, stride } = grid;
        let (scale, stride) = (scale as u32, stride as u32);
        let mut tiles = Vec::with_capacity(self.tile_count());
        for &(columns, rows) in self.grids() {
            let width = 48 * scale / columns;
            let height = 24 * scale / rows;
            for y in 0..rows {
                for x in 0..columns {
                    tiles.push([
                        8 * scale + x * width,
                        4 * scale + y * height,
                        width / stride,
                        height / stride,
                    ]);
                }
            }
        }
        tiles
    }
}

#[derive(Clone, Copy)]
struct MotionGrid {
    scale: usize,
    stride: usize,
}

impl MotionGrid {
    fn sensor(resolution: SensorResolution, population: Population) -> Self {
        Self { scale: resolution.angular_scale() as usize, stride: population.stride(resolution) as usize }
    }

    fn calibration(resolution: SensorResolution, population: Population) -> Self {
        let grid = Self::sensor(resolution, population);
        Self { scale: grid.scale / grid.stride, stride: 1 }
    }

    fn width(self) -> usize {
        64 * self.scale + 1
    }

    fn pixel_count(self) -> usize {
        self.width() * (32 * self.scale + 1)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Readout {
    pub raw_inverse_depth: f32,
    pub trace_norm: f32,
    pub fresh_spikes: u32,
}

impl Readout {
    pub fn depth(self) -> Option<f32> {
        bounded_depth(self.raw_inverse_depth, DEFAULT_DEPTH_RANGE)
    }
}

pub struct LifReference {
    membrane: [f32; NEURONS],
    trace: [f32; NEURONS],
}

impl Default for LifReference {
    fn default() -> Self {
        Self { membrane: [0.0; NEURONS], trace: [0.0; NEURONS] }
    }
}

impl LifReference {
    /// One observation interval. None for right means no valid lateral probe.
    pub fn observe(
        &mut self,
        previous: &[u8; PIXEL_BYTES],
        current: &[u8; PIXEL_BYTES],
        right: Option<f32>,
        weights: &Weights,
    ) -> Readout {
        self.observe_frame(previous, current, right, weights, SensorResolution::Baseline)
            .expect("fixed baseline image size")
    }

    pub fn observe_frame(
        &mut self,
        previous: &[u8],
        current: &[u8],
        right: Option<f32>,
        weights: &Weights,
        resolution: SensorResolution,
    ) -> Result<Readout, ProtocolError> {
        let grid = MotionGrid::sensor(resolution, Population::Baseline);
        if previous.len() != grid.pixel_count() || current.len() != grid.pixel_count() {
            return Err(ProtocolError::ImageSize);
        }
        Ok(self.observe_grid(previous, current, right, weights, grid))
    }

    fn observe_grid(
        &mut self,
        previous: &[u8],
        current: &[u8],
        right: Option<f32>,
        weights: &Weights,
        grid: MotionGrid,
    ) -> Readout {
        let tiles = Population::Baseline.tiles_on(grid);
        let features = motion_features(previous, current, grid, &tiles);
        let body = CHANNEL_CENTERS.map(|center| match right {
            Some(distance) => (1.0 - (distance - center).abs() / 3.0).max(0.0),
            None => 0.0,
        });
        let mut fresh_spikes = 0;
        for (feature_index, value) in features.into_iter().enumerate() {
            for (body_index, activation) in body.into_iter().enumerate() {
                let i = feature_index * BODY_CHANNELS + body_index;
                let current = CURRENT_GAIN * value * activation;
                fresh_spikes += integrate(current, right.is_some(), &mut self.membrane[i], &mut self.trace[i]);
            }
        }
        self.readout(weights, fresh_spikes)
    }

    fn readout(&self, weights: &Weights, fresh_spikes: u32) -> Readout {
        let mut raw_inverse_depth = weights[NEURONS];
        let mut trace_norm = 1.0;
        for (&weight, &trace) in weights.iter().zip(&self.trace) {
            raw_inverse_depth += weight * trace;
            trace_norm += trace * trace;
        }
        Readout { raw_inverse_depth, trace_norm, fresh_spikes }
    }
}

fn integrate(current: f32, valid: bool, voltage: &mut f32, trace: &mut f32) -> u32 {
    let mut spikes = 0;
    for _ in 0..4 {
        let next = LEAK * *voltage + (1.0 - LEAK) * current;
        let fired = valid && next >= 1.0;
        spikes += u32::from(fired);
        *voltage = if fired { 0.0 } else { next };
        *trace = TRACE_LEAK * *trace + (1.0 - TRACE_LEAK) * f32::from(u8::from(fired));
    }
    spikes
}

fn motion_features(prev: &[u8], curr: &[u8], grid: MotionGrid, tiles: &[[u32; 4]]) -> Vec<f32> {
    let mut output = Vec::with_capacity(tiles.len() * OFFSETS.len() * 2);
    let width = grid.width();
    let centered = |value: u8| f32::from(value) * (2.0 / 255.0) - 1.0;
    for &tile in tiles {
        let [x0, y0, columns, rows] = tile.map(|component| component as usize);
        let count = columns * rows;
        // The 144-sample detector uses the same fixed contrast floor as WGSL.
        let contrast_floor = if count == 144 { 2.88 } else { 0.02 * count as f32 };
        for offset in OFFSETS {
            let mut direction = 0.0;
            let mut energy = 0.0;
            for y in 0..rows {
                for x in 0..columns {
                    let a = (y0 + y * grid.stride) * width + x0 + x * grid.stride;
                    let b = a + offset * grid.scale;
                    let (p, q) = (centered(prev[a]), centered(prev[b]));
                    let (r, s) = (centered(curr[a]), centered(curr[b]));
                    direction += p * s - q * r;
                    energy += p * p + q * q + r * r + s * s;
                }
            }
            let score = (direction / (contrast_floor + 0.25 * energy)).clamp(-1.0, 1.0);
            output.extend([score.max(0.0), (-score).max(0.0)]);
        }
    }
    output
}

pub struct Calibration<W = Weights> {
    pub weights: W,
    pub training_pairs: usize,
    pub evaluated_pairs: usize,
    pub held_out_pairs: usize,
    pub held_out_mae: Option<f32>,
    pub constant_mae: f32,
}

pub fn calibrate() -> Calibration {
    calibrate_for(SensorResolution::Baseline)
}

pub fn calibrate_for(resolution: SensorResolution) -> Calibration {
    let model = fit_population(resolution, Population::Baseline);
    Calibration {
        weights: model.weights.try_into().expect("fixed baseline calibration size"),
        training_pairs: model.training_pairs,
        held_out_pairs: model.held_out_pairs,
        evaluated_pairs: model.evaluated_pairs,
        held_out_mae: model.held_out_mae,
        constant_mae: model.constant_mae,
    }
}

pub fn calibrate_population(
    resolution: SensorResolution,
    population: Population,
) -> Option<Calibration<Vec<f32>>> {
    population.supports(resolution).then(|| fit_population(resolution, population))
}

fn fit_population(resolution: SensorResolution, population: Population) -> Calibration<Vec<f32>> {
    let grid = MotionGrid::calibration(resolution, population);
    let tiles = population.tiles_on(grid);
    let neurons = population.neurons();
    let centers = population.channel_centers();
    const TRAIN_DEPTHS: [f32; 11] = [28.0, 32.0, 36.0, 40.0, 48.0, 56.0, 64.0, 80.0, 96.0, 112.0, 128.0];
    const TEST_DEPTHS: [f32; 9] = [30.0, 34.0, 44.0, 52.0, 60.0, 72.0, 88.0, 104.0, 120.0];
    let mut weights = vec![0.0; neurons + 1];
    weights[neurons] = TRAIN_DEPTHS.iter().map(|depth| REFERENCE_DEPTH / depth).sum::<f32>()
        / TRAIN_DEPTHS.len() as f32;
    let constant = REFERENCE_DEPTH / weights[neurons];
    let mut training = Vec::new();
    for seed in 0..12 {
        for depth in TRAIN_DEPTHS {
            let previous = planar_frame(depth, 0.0, seed, grid);
            for right in CHANNEL_CENTERS {
                let current = planar_frame(depth, right, seed, grid);
                let features = motion_features(&previous, &current, grid, &tiles);
                let trace = CalibrationTrace::from_motion(&features, right, centers);
                if !trace.entries.is_empty() {
                    training.push((trace, REFERENCE_DEPTH / depth));
                }
            }
        }
    }
    // Fixed modular ordering mixes depths without a random dependency.
    // Training in alternating directions also avoids always ending at far depths.
    for epoch in 0..12 {
        for offset in 0..training.len() {
            let shifted = (offset + epoch * 17) % training.len();
            let index = if epoch % 2 == 0 { shifted } else { training.len() - 1 - shifted };
            let (trace, target) = &training[index];
            trace.train(&mut weights, *target);
        }
    }
    let mut error = 0.0;
    let mut constant_error = 0.0;
    let mut estimates = 0;
    let mut total = 0;
    for seed in 100..104 {
        for depth in TEST_DEPTHS {
            let previous = planar_frame(depth, 0.0, seed, grid);
            for right in [-5.0, -2.56, 2.56, 5.0] {
                let current = planar_frame(depth, right, seed, grid);
                let features = motion_features(&previous, &current, grid, &tiles);
                let trace = CalibrationTrace::from_motion(&features, right, centers);
                total += 1;
                constant_error += (constant - depth).abs();
                let estimate = REFERENCE_DEPTH / trace.readout(&weights);
                if !trace.entries.is_empty() && estimate.is_finite() && estimate > 0.0 {
                    estimates += 1;
                    error += (estimate - depth).abs();
                }
            }
        }
    }
    Calibration {
        weights,
        training_pairs: training.len(),
        evaluated_pairs: estimates,
        held_out_pairs: total,
        held_out_mae: (estimates != 0).then(|| error / estimates as f32),
        constant_mae: constant_error / total as f32,
    }
}

// Each calibration pair starts with a reset network. Cache only its spiking
// traces so the fit can reuse them without storing dense copies of the bank.
struct CalibrationTrace {
    entries: Vec<(u32, f32)>,
    norm: f32,
}

impl CalibrationTrace {
    fn from_motion(features: &[f32], right: f32, centers: &[f32]) -> Self {
        let mut trace = Self { entries: Vec::new(), norm: 1.0 };
        let body: Vec<_> = centers.iter()
            .map(|&center| (1.0 - (right - center).abs() / 3.0).max(0.0))
            .collect();
        for (i, value) in features.iter().copied().enumerate() {
            for (channel, &activation) in body.iter().enumerate() {
                let current = CURRENT_GAIN * value * activation;
                if current < 1.0 {
                    continue;
                }
                let mut voltage = 0.0;
                let mut value = 0.0;
                integrate(current, true, &mut voltage, &mut value);
                if value > 0.0 {
                    trace.norm += value * value;
                    trace.entries.push(((i * body.len() + channel) as u32, value));
                }
            }
        }
        trace
    }

    fn readout(&self, weights: &[f32]) -> f32 {
        let mut inverse = weights[weights.len() - 1];
        for &(i, value) in &self.entries {
            inverse += weights[i as usize] * value;
        }
        inverse
    }

    fn train(&self, weights: &mut [f32], target: f32) {
        let scale = LEARNING_RATE * (target - self.readout(weights)) / self.norm;
        for &(i, value) in &self.entries {
            weights[i as usize] += scale * value;
        }
        let bias = weights.last_mut().expect("readout bias");
        *bias += scale;
    }
}

/// Planar stimuli have exact calibration independent of the score from a live map.
pub fn planar_pair(depth: f32, right: f32, seed: u32) -> ([u8; PIXEL_BYTES], [u8; PIXEL_BYTES]) {
    let (previous, current) = planar_pair_for(SensorResolution::Baseline, depth, right, seed);
    (
        previous.try_into().expect("baseline pixel count"),
        current.try_into().expect("baseline pixel count"),
    )
}

pub fn planar_pair_for(
    resolution: SensorResolution,
    depth: f32,
    right: f32,
    seed: u32,
) -> (Vec<u8>, Vec<u8>) {
    planar_pair_on_grid(depth, right, seed, MotionGrid::sensor(resolution, Population::Baseline))
}

fn planar_pair_on_grid(depth: f32, right: f32, seed: u32, grid: MotionGrid) -> (Vec<u8>, Vec<u8>) {
    (planar_frame(depth, 0.0, seed, grid), planar_frame(depth, right, seed, grid))
}

fn planar_frame(depth: f32, right: f32, seed: u32, grid: MotionGrid) -> Vec<u8> {
    let mut pixels = vec![0; grid.pixel_count()];
    let width = grid.width();
    let scale = grid.scale as f32;
    let focal = 64.0 * scale;
    for (i, value) in pixels.iter_mut().enumerate() {
        let x = (i % width) as f32 - 32.0 * scale;
        let y = (i / width) as f32 - 16.0 * scale;
        *value = calibration_luminance(x * depth / focal + right, y * depth / focal, seed);
    }
    pixels
}

pub fn calibration_luminance(right: f32, down: f32, seed: u32) -> u8 {
    let x = right + 0.31 * seed as f32;
    let y = down - 0.53 * seed as f32;
    let fine = texture(x, y, 2.25 + (seed % 5) as f32 * 0.30, seed);
    let coarse = texture(x, y, 6.5 + (seed % 7) as f32 * 0.50, seed ^ 0x491);
    let contrast = 0.72 + (seed % 4) as f32 * 0.08;
    let luma = 0.5 + contrast * (0.65 * fine + 0.35 * coarse - 0.5);
    (255.0 * luma).round() as u8
}

fn texture(x: f32, y: f32, size: f32, seed: u32) -> f32 {
    let x = x / size;
    let y = y / size;
    let (i, j) = (x.floor() as i32, y.floor() as i32);
    let (u, v) = (x - i as f32, y - j as f32);
    let mix = |a: f32, b: f32, t: f32| a + (b - a) * t;
    mix(mix(cell(i, j, seed), cell(i + 1, j, seed), u),
        mix(cell(i, j + 1, seed), cell(i + 1, j + 1, seed), u), v)
}

fn cell(x: i32, y: i32, seed: u32) -> f32 {
    let mut hash = (x as u32).wrapping_mul(0x9e37_79b1)
        ^ (y as u32).wrapping_mul(0x85eb_ca77) ^ seed.wrapping_mul(0xc2b2_ae3d);
    hash ^= hash >> 16;
    hash = hash.wrapping_mul(0x7feb_352d);
    hash ^= hash >> 15;
    hash = hash.wrapping_mul(0x846c_a68b);
    hash ^= hash >> 16;
    ((hash >> 24) as f32) / 255.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readout_rejects_depth_beyond_the_sensor_and_nonfinite_values() {
        assert_eq!(bounded_depth(1.0, DEFAULT_DEPTH_RANGE), Some(64.0));
        assert!(bounded_depth(REFERENCE_DEPTH / DEFAULT_DEPTH_RANGE, DEFAULT_DEPTH_RANGE).is_some());
        for inverse in [0.001, f32::MIN_POSITIVE, f32::INFINITY, f32::NAN, -1.0] {
            assert_eq!(bounded_depth(inverse, DEFAULT_DEPTH_RANGE), None);
        }
        assert_eq!(bounded_depth(0.5, 96.0), None);
    }

    #[test]
    fn stationary_frame_has_no_spikes_and_lateral_motion_drives_the_bank() {
        let (previous, moved) = planar_pair(64.0, 4.0, 5);
        let weights = [0.0; WEIGHT_COUNT];
        let stationary = LifReference::default().observe(&previous, &previous, Some(4.0), &weights);
        assert_eq!(stationary.fresh_spikes, 0);
        let shifted = LifReference::default().observe(&previous, &moved, Some(4.0), &weights);
        assert!(shifted.fresh_spikes > 0);
    }

    #[test]
    fn calibration_generalizes_across_planar_depths() {
        let report = calibrate();
        assert!(report.training_pairs >= 780);
        assert!(report.evaluated_pairs >= 132);
        assert!(report.held_out_mae.unwrap() < report.constant_mae);
    }

    #[test]
    fn high_resolution_features_match_the_compact_calibration_grid() {
        let mode = SensorResolution::High;
        let population = Population::Baseline;
        let full = MotionGrid::sensor(mode, population);
        let sampled = MotionGrid::calibration(mode, population);
        let (full_prev, full_curr) = planar_pair_for(mode, 60.0, -4.0, 105);
        let (grid_prev, grid_curr) = planar_pair_on_grid(60.0, -4.0, 105, sampled);
        assert_eq!(grid_prev.len(), 129 * 65);
        assert_eq!(
            motion_features(&full_prev, &full_curr, full, &population.tiles_on(full)),
            motion_features(&grid_prev, &grid_curr, sampled, &population.tiles_on(sampled)),
        );
    }

    #[test]
    fn population_tiles_fit_both_runtime_and_calibration_frames() {
        for (population, neurons) in [
            (Population::Baseline, 384), (Population::Tiles16, 768),
            (Population::Tiles32, 1536), (Population::Tiles128, 8192), (Population::Wide, 129_024),
        ] {
            assert_eq!(population.neurons(), neurons);
            assert_eq!(neurons % 64, 0);
            for resolution in [SensorResolution::Baseline, SensorResolution::Compact, SensorResolution::High] {
                if !population.supports(resolution) {
                    continue;
                }
                let full = MotionGrid::sensor(resolution, population);
                let sampled = MotionGrid::calibration(resolution, population);
                let full_tiles = population.tiles_on(full);
                let sampled_tiles = population.tiles_on(sampled);
                assert_eq!(full_tiles.len() * OFFSETS.len() * 2 * population.channel_centers().len(), neurons);
                for ([x, y, w, h], compact) in full_tiles.into_iter().zip(sampled_tiles) {
                    let (x, y, w, h) = (x as usize, y as usize, w as usize, h as usize);
                    assert!(w > 0 && h > 0);
                    assert_eq!(compact, [(x / full.stride) as u32, (y / full.stride) as u32, w as u32, h as u32]);
                    assert!(x + (w - 1) * full.stride + 8 * full.scale < full.width());
                    assert!(y + (h - 1) * full.stride < 32 * full.scale + 1);
                }
            }
        }
    }

    #[test]
    fn supervised_update_uses_the_trace_and_moves_output_toward_target() {
        let trace = CalibrationTrace {
            entries: (0..NEURONS as u32).map(|i| (i, 0.5)).collect(),
            norm: 97.0,
        };
        let mut weights = [0.0; WEIGHT_COUNT];
        trace.train(&mut weights, 1.0);
        assert!(weights[0] > 0.0);
        assert_eq!(weights[0], 0.5 * weights[NEURONS]);
        assert!((weights[NEURONS] + weights[0] * 192.0 - LEARNING_RATE).abs() < 1e-6);
    }
}
