//! A headless luminance sensor for Project Mantis.

pub mod bsp;
mod cpu;

pub use cpu::{render, CpuRenderer};

use std::{error::Error, fmt, io};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vec3(pub f64, pub f64, pub f64);

impl Vec3 {
    fn dot(self, other: Self) -> f64 {
        self.0 * other.0 + self.1 * other.1 + self.2 * other.2
    }

    fn cross(self, other: Self) -> Self {
        Self(
            self.1 * other.2 - self.2 * other.1,
            self.2 * other.0 - self.0 * other.2,
            self.0 * other.1 - self.1 * other.0,
        )
    }

    fn add(self, other: Self) -> Self {
        Self(self.0 + other.0, self.1 + other.1, self.2 + other.2)
    }

    fn scaled(self, scale: f64) -> Self {
        Self(self.0 * scale, self.1 * scale, self.2 * scale)
    }

    fn finite(self) -> bool {
        self.0.is_finite() && self.1.is_finite() && self.2.is_finite()
    }

    fn unit(self) -> Option<Self> {
        let scale = self.0.abs().max(self.1.abs()).max(self.2.abs());
        if !self.finite() || scale == 0.0 {
            return None;
        }
        let stable = Self(self.0 / scale, self.1 / scale, self.2 / scale);
        Some(stable.scaled(stable.dot(stable).sqrt().recip()))
    }
}

/// A bounded segment with a unit direction. Distances use map units.
#[derive(Clone, Copy, Debug)]
pub struct Ray {
    origin: Vec3,
    direction: Vec3,
    limit: f64,
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3, limit: f64) -> Result<Self, RenderError> {
        let direction = direction.unit().ok_or(RenderError::InvalidRay)?;
        if !origin.finite() || !limit.is_finite() || limit <= 0.0 {
            return Err(RenderError::InvalidRay);
        }
        let ray = Self { origin, direction, limit };
        if !ray.point_at(limit).finite() {
            return Err(RenderError::InvalidRay);
        }
        Ok(ray)
    }

    pub fn origin(self) -> Vec3 {
        self.origin
    }

    pub fn direction(self) -> Vec3 {
        self.direction
    }

    pub fn limit(self) -> f64 {
        self.limit
    }

    pub fn point_at(self, distance: f64) -> Vec3 {
        self.origin.add(self.direction.scaled(distance))
    }
}

/// Implemented by trusted world code. Each query returns the nearest contact
/// distance in [0, ray.limit()], a miss, or an explicit query error.
pub trait Raycaster {
    type Error;
    fn first_hit(&mut self, ray: Ray) -> Result<Option<f64>, Self::Error>;
}

#[derive(Debug, PartialEq)]
pub enum RenderError<E = std::convert::Infallible> {
    InvalidCamera,
    InvalidImage,
    InvalidRay,
    InvalidHit,
    Query(E),
}

impl<E: fmt::Display> fmt::Display for RenderError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidCamera => f.write_str("invalid camera pose or focal length"),
            Self::InvalidImage => f.write_str("invalid image dimensions, pixel count or range"),
            Self::InvalidRay => f.write_str("invalid ray geometry"),
            Self::InvalidHit => f.write_str("raycaster returned a hit outside the ray"),
            Self::Query(error) => write!(f, "ray query failed: {error}"),
        }
    }
}

impl<E: Error + 'static> Error for RenderError<E> {}

/// Right-handed Y-up world, with image origin in the upper left.
/// Calibration uses a square pixel, centered pinhole model.
#[derive(Clone, Copy, Debug)]
pub struct Camera {
    eye: Vec3,
    forward: Vec3,
    right: Vec3,
    up: Vec3,
    focal_pixels: f64,
}

impl Camera {
    pub fn new(
        eye: Vec3,
        forward: Vec3,
        up_hint: Vec3,
        focal_pixels: f64,
    ) -> Result<Self, RenderError> {
        if !eye.finite() || !focal_pixels.is_finite() || focal_pixels <= 0.0 {
            return Err(RenderError::InvalidCamera);
        }
        let forward = forward.unit().ok_or(RenderError::InvalidCamera)?;
        let up_hint = up_hint.unit().ok_or(RenderError::InvalidCamera)?;
        let right = forward.cross(up_hint);
        if right.dot(right) <= 1e-24 {
            return Err(RenderError::InvalidCamera);
        }
        let right = right.unit().ok_or(RenderError::InvalidCamera)?;
        let up = right.cross(forward);
        Ok(Self { eye, forward, right, up, focal_pixels })
    }

    pub fn eye(self) -> Vec3 {
        self.eye
    }

    pub fn forward(self) -> Vec3 {
        self.forward
    }

    pub fn right(self) -> Vec3 {
        self.right
    }

    pub fn up(self) -> Vec3 {
        self.up
    }

    pub fn focal_pixels(self) -> f64 {
        self.focal_pixels
    }

    /// Parallel optical axes with a total eye separation of `baseline`.
    pub fn stereo_pair(self, baseline: f64) -> Result<[Self; 2], RenderError> {
        if !baseline.is_finite() || baseline <= 0.0 {
            return Err(RenderError::InvalidCamera);
        }
        let eye_offset = self.right.scaled(baseline * 0.5);
        let left = Self { eye: self.eye.add(eye_offset.scaled(-1.0)), ..self };
        let right = Self { eye: self.eye.add(eye_offset), ..self };
        if !left.eye.finite() || !right.eye.finite() || left.eye == right.eye {
            return Err(RenderError::InvalidCamera);
        }
        Ok([left, right])
    }
}

#[derive(Debug, PartialEq)]
pub struct GrayFrame {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

impl GrayFrame {
    /// Allocate a reusable 8-bit, row-major frame with the given dimensions.
    pub fn new([width, height]: [u32; 2]) -> Result<Self, RenderError> {
        let count = u64::from(width) * u64::from(height);
        if count == 0 || count > 4_194_304 {
            return Err(RenderError::InvalidImage);
        }
        Ok(Self { width, height, pixels: vec![0; count as usize] })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Backend write access. The pixel count and dimensions are fixed.
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.pixels
    }

    /// Minimal grayscale export for offline inspection.
    pub fn write_pgm(&self, mut writer: impl io::Write) -> io::Result<()> {
        write!(writer, "P5\n{} {}\n255\n", self.width, self.height)?;
        writer.write_all(&self.pixels)
    }
}

/// Captures a view into a frame owned by the engine. A rendering failure
/// leaves the previous frame intact. The output contains only luminance.
pub trait SensorRenderer {
    type Error;

    fn render_into(&mut self, camera: Camera, output: &mut GrayFrame) -> Result<(), Self::Error>;
}
