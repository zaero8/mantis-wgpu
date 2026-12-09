//! Frozen-checkpoint evaluation. Callers own result formatting and output.

use crate::{SensorSettings, controller::SensorResolution, hall::{self, Control, Motion, Sample},
    lif::{self, Population}, lif_gpu::{DepthStatus, LifGpu}, raster::Shading};
use mantis_world::WorldConfig;
use std::{error::Error, io};

#[derive(Clone, Copy, Debug)]
pub struct EvalConfig {
    pub motion: Motion,
    pub probe_step: f64,
    pub control: Control,
}

pub struct EvalReport {
    pub config: EvalConfig,
    pub adapter: wgpu::AdapterInfo,
    pub probes: Vec<Sample>,
    pub overall: Metrics,
    /// Below 28, 28 to below 80, 80 to 128, and above 128 map units.
    pub bands: [Metrics; 4],
}

#[derive(Clone, Copy, Debug)]
pub struct Metrics {
    pub total: usize,
    pub estimates: usize,
    pub invalid_readouts: usize,
    pub mae: Option<f64>,
    pub median: Option<f64>,
    pub inverse_mae: Option<f64>,
    pub constant_answered_mae: Option<f64>,
    pub constant_mae: Option<f64>,
    pub fallback_mae: Option<f64>,
}

pub fn evaluate(weights: &[f32], settings: EvalConfig) -> Result<EvalReport, Box<dyn Error>> {
    if !(0.75..=7.5).contains(&settings.probe_step) {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "probe step must be from 0.75 through 7.5").into());
    }
    let mut config = WorldConfig::default();
    config.walk_speed = settings.probe_step * f64::from(config.tick_hz);
    let sensor = SensorResolution::High;
    let sensor_settings = SensorSettings {
        focal_pixels: sensor.focal_pixels(), range: f64::from(lif::DEFAULT_DEPTH_RANGE), background: 0,
    };
    let hall = hall::Hall::prepare(hall::Split::HeldOut, settings.motion, config)?;
    let mut gpu = LifGpu::connect_population(weights, sensor, Population::Tiles128)?;
    gpu.attach_raster(hall.scene()?, sensor_settings.range as f32, sensor_settings.background, Shading::BakedLight, true)?;

    let mut probes = Vec::new();
    let mut overall = EvalStats::default();
    let mut bands: [EvalStats; 4] = Default::default();
    for index in 0..hall.len() {
        let sample = hall.observe_controlled(sensor_settings, &mut gpu, index, settings.control)?;
        let band = match sample.reference {
            depth if depth < 28.0 - 1e-8 => 0,
            depth if depth < 80.0 - 1e-8 => 1,
            depth if depth <= 128.0 + 1e-8 => 2,
            _ => 3,
        };
        overall.record(sample.reference, sample.prediction.depth, sample.prediction.status);
        bands[band].record(sample.reference, sample.prediction.depth, sample.prediction.status);
        probes.push(sample);
    }
    Ok(EvalReport {
        config: settings, adapter: gpu.adapter_info().clone(), probes,
        overall: overall.metrics(), bands: bands.map(EvalStats::metrics),
    })
}

#[derive(Default)]
struct EvalStats {
    total: usize,
    errors: Vec<f64>,
    inverse_error: f64,
    constant_answered: f64,
    constant_all: f64,
    fallback_error: f64,
    invalid_readouts: usize,
}

impl EvalStats {
    fn record(&mut self, reference: f64, estimate: Option<f32>, status: DepthStatus) {
        // The median depth in the scripted training hall.
        const CONSTANT_DEPTH: f64 = 64.0;
        let constant = (CONSTANT_DEPTH - reference).abs();
        self.total += 1;
        self.constant_all += constant;
        self.invalid_readouts += (status == DepthStatus::InvalidReadout) as usize;
        if let Some(estimate) = estimate.map(f64::from) {
            let error = (estimate - reference).abs();
            self.errors.push(error);
            self.inverse_error += (f64::from(lif::REFERENCE_DEPTH) / estimate
                - f64::from(lif::REFERENCE_DEPTH) / reference).abs();
            self.constant_answered += constant;
            self.fallback_error += error;
        } else {
            self.fallback_error += constant;
        }
    }

    fn metrics(mut self) -> Metrics {
        let estimates = self.errors.len();
        self.errors.sort_unstable_by(f64::total_cmp);
        let total = self.total;
        Metrics {
            total,
            estimates,
            invalid_readouts: self.invalid_readouts,
            mae: (estimates > 0).then(|| self.errors.iter().sum::<f64>() / estimates as f64),
            median: (estimates > 0).then(|| (self.errors[(estimates - 1) / 2] + self.errors[estimates / 2]) / 2.0),
            inverse_mae: (estimates > 0).then(|| self.inverse_error / estimates as f64),
            constant_answered_mae: (estimates > 0).then(|| self.constant_answered / estimates as f64),
            constant_mae: (total > 0).then(|| self.constant_all / total as f64),
            fallback_mae: (total > 0).then(|| self.fallback_error / total as f64),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluation_accounts_for_abstentions_and_keeps_a_matched_constant() {
        let mut stats = EvalStats::default();
        stats.record(48.0, Some(52.0), DepthStatus::Estimate);
        stats.record(128.0, None, DepthStatus::InvalidReadout);
        assert_eq!(stats.errors, vec![4.0]);
        assert_eq!(stats.total, 2);
        assert_eq!(stats.invalid_readouts, 1);
        assert_eq!(stats.constant_answered, 16.0);
        assert_eq!(stats.constant_all, 80.0);
        assert_eq!(stats.fallback_error, 68.0);
    }

}
