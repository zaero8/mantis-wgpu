use crate::{Camera, GrayFrame, Ray, Raycaster, RenderError, SensorRenderer, Vec3};

/// Reference CPU backend. Bind a scene query and luminance sampler once, then
/// capture committed camera poses into frames owned by the engine.
pub struct CpuRenderer<T, S> {
    world: T,
    luminance_at: S,
    range: f64,
    background: u8,
    staging: Vec<u8>,
}

impl<T: Raycaster, S: Fn(Vec3) -> u8> CpuRenderer<T, S> {
    pub fn new(world: T, luminance_at: S, range: f64, background: u8) -> Result<Self, RenderError> {
        if !range.is_finite() || range <= 0.0 {
            return Err(RenderError::InvalidImage);
        }
        Ok(Self { world, luminance_at, range, background, staging: Vec::new() })
    }
}

impl<T: Raycaster, S: Fn(Vec3) -> u8> SensorRenderer for CpuRenderer<T, S> {
    type Error = RenderError<T::Error>;

    fn render_into(&mut self, camera: Camera, output: &mut GrayFrame) -> Result<(), Self::Error> {
        self.staging.resize(output.pixels.len(), 0);
        sample_into(
            camera,
            &mut self.world,
            [output.width, output.height],
            self.range,
            self.background,
            &self.luminance_at,
            &mut self.staging,
        )?;
        std::mem::swap(&mut output.pixels, &mut self.staging);
        Ok(())
    }
}

/// Capture a single view without setting up a reusable renderer.
pub fn render<T: Raycaster>(
    camera: Camera,
    world: &mut T,
    dimensions: [u32; 2],
    range: f64,
    background: u8,
    luminance_at: impl Fn(Vec3) -> u8,
) -> Result<GrayFrame, RenderError<T::Error>> {
    if !range.is_finite() || range <= 0.0 {
        return Err(RenderError::InvalidImage);
    }
    let mut output = GrayFrame::new(dimensions).map_err(|_| RenderError::InvalidImage)?;
    sample_into(camera, world, dimensions, range, background, &luminance_at, &mut output.pixels)?;
    Ok(output)
}

fn sample_into<T: Raycaster>(
    camera: Camera,
    world: &mut T,
    dimensions: [u32; 2],
    range: f64,
    background: u8,
    luminance_at: &impl Fn(Vec3) -> u8,
    pixels: &mut [u8],
) -> Result<(), RenderError<T::Error>> {
    let [width, height] = dimensions;
    for (row, line) in pixels.chunks_exact_mut(width as usize).enumerate() {
        let y = (f64::from(height) * 0.5 - (row as f64 + 0.5)) / camera.focal_pixels;
        for (col, pixel) in line.iter_mut().enumerate() {
            let x = (col as f64 + 0.5 - f64::from(width) * 0.5) / camera.focal_pixels;
            let direction = camera.forward.add(camera.right.scaled(x)).add(camera.up.scaled(y));
            let ray = Ray::new(camera.eye, direction, range).map_err(|_| RenderError::InvalidRay)?;
            *pixel = match world.first_hit(ray).map_err(RenderError::Query)? {
                Some(distance) if distance.is_finite() && (0.0..=range).contains(&distance) => {
                    luminance_at(ray.point_at(distance))
                }
                Some(_) => return Err(RenderError::InvalidHit),
                None => background,
            };
        }
    }
    Ok(())
}
