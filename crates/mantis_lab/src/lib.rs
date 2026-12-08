//! Composition of the authoritative world, sensory capture, and CPU evaluation.

use mantis_cpu_renderer::{
    Camera, CpuRenderer, Ray, Raycaster, RenderError, SensorRenderer, Vec3 as RenderVec,
};
use mantis_world::{
    Action, BspError, InlinePolicy, MapInfo, PointQueries, PreparedScene, Snapshot, TraceError,
    Transition, Vec3, World, WorldConfig, WorldError,
};
use std::{env, error::Error, fmt, path::{Path, PathBuf}, sync::Arc};

pub use mantis_cpu_renderer::GrayFrame;

pub mod controller;
pub mod lif;
#[cfg(feature = "gpu-stub")]
pub mod lif_gpu;
#[cfg(feature = "gpu-stub")]
pub mod gpu;
#[cfg(feature = "gpu-stub")]
pub use mantis_wgpu_renderer as raster;

/// Runtime base directory for models and results.
pub fn default_data_parent() -> PathBuf {
    if let Some(path) = env::var_os("MANTIS_DATA_DIR").filter(|path| !path.is_empty()) {
        return PathBuf::from(path);
    }
    if let Ok(cwd) = env::current_dir() {
        if let Some(checkout) = cwd.ancestors().find(|path| {
            path.join("Cargo.toml").is_file() && path.join("crates/mantis_lab/Cargo.toml").is_file()
        }) {
            return checkout.parent().unwrap_or(checkout).to_path_buf();
        }
    }
    env::current_exe().ok().as_deref().and_then(Path::parent).map_or_else(
        || PathBuf::from("."), Path::to_path_buf,
    )
}

/// Default results directory below the runtime data parent.
pub fn default_results_dir() -> PathBuf {
    default_data_parent().join("mantis-wgpu-results")
}

#[derive(Debug)]
pub enum LabError {
    PhysicalPreparation(BspError),
    PointPreparation(BspError),
    World(WorldError),
    Camera(RenderError),
    Capture(Box<dyn Error + Send + Sync>),
    Evaluation(TraceError),
}

impl fmt::Display for LabError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PhysicalPreparation(error) => write!(f, "prepare body collision: {error}"),
            Self::PointPreparation(error) => write!(f, "prepare eye-point queries: {error}"),
            Self::World(error) => write!(f, "world step or pose: {error}"),
            Self::Camera(error) => write!(f, "sensor setup or projection: {error}"),
            Self::Capture(error) => write!(f, "capture luminance frame: {error}"),
            Self::Evaluation(error) => write!(f, "evaluate reference depth: {error}"),
        }
    }
}

impl Error for LabError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::PhysicalPreparation(error) => Some(error),
            Self::PointPreparation(error) => Some(error),
            Self::Evaluation(error) => Some(error),
            Self::World(error) => Some(error),
            Self::Camera(error) => Some(error),
            Self::Capture(error) => Some(error.as_ref()),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SensorSettings {
    pub focal_pixels: f64,
    pub range: f64,
    pub background: u8,
}

pub struct Arena {
    world: World,
    scene: PreparedScene,
}

impl Arena {
    pub fn prepare(bytes: impl Into<Arc<[u8]>>, config: WorldConfig) -> Result<Self, LabError> {
        Self::prepare_with_policy(bytes, config, InlinePolicy::Reject)
    }

    /// Both query views share one immutable decode of the source's planes.
    pub fn prepare_with_policy(
        bytes: impl Into<Arc<[u8]>>,
        config: WorldConfig,
        inline: InlinePolicy,
    ) -> Result<Self, LabError> {
        let scene = PreparedScene::from_bsp_with_policy(bytes, inline)
            .map_err(LabError::PhysicalPreparation)?;
        scene.point_queries().map_err(LabError::PointPreparation)?;
        let world = scene.instantiate(config).map_err(LabError::World)?;
        Ok(Self { world, scene })
    }

    pub fn map_info(&self) -> MapInfo {
        self.scene.info()
    }

    pub fn source_bytes(&self) -> &[u8] {
        self.scene.source_bytes()
    }

    fn raycaster(&self) -> WorldRaycaster<'_> {
        WorldRaycaster(self.scene.point_queries().expect("point tree validated during preparation"))
    }

    pub fn world(&self) -> &World {
        &self.world
    }

    pub fn observer<'a, S: Fn(RenderVec) -> u8>(
        &'a self,
        settings: SensorSettings,
        sample_luminance: S,
    ) -> Result<Observer<'a, CpuRenderer<WorldRaycaster<'a>, S>>, LabError> {
        let renderer = CpuRenderer::new(
            self.raycaster(), sample_luminance, settings.range, settings.background,
        ).map_err(LabError::Camera)?;
        self.with_renderer(settings.focal_pixels, renderer)
    }

    pub fn with_renderer<R>(
        &self,
        focal_pixels: f64,
        renderer: R,
    ) -> Result<Observer<'_, R>, LabError>
    where
        R: SensorRenderer,
        R::Error: Error + Send + Sync + 'static,
    {
        if !focal_pixels.is_finite() || focal_pixels <= 0.0 {
            return Err(LabError::Camera(RenderError::InvalidCamera));
        }
        Ok(Observer { world: &self.world, renderer, focal_pixels })
    }

    pub fn evaluator(&self) -> Evaluator<'_> {
        Evaluator { world: &self.world, rays: self.raycaster() }
    }
}

pub struct Observer<'a, R> {
    world: &'a World,
    renderer: R,
    focal_pixels: f64,
}

impl<R: SensorRenderer> Observer<'_, R>
where
    R::Error: Error + Send + Sync + 'static,
{
    pub fn camera(&self, state: &Snapshot) -> Result<Camera, LabError> {
        let pose = self.world.eye_pose(state).map_err(LabError::World)?;
        Camera::new(
            render_vec(pose.position), render_vec(pose.forward), render_vec(pose.up), self.focal_pixels,
        ).map_err(LabError::Camera)
    }

    pub fn capture(&mut self, state: &Snapshot, frame: &mut GrayFrame) -> Result<(), LabError> {
        let camera = self.camera(state)?;
        self.renderer.render_into(camera, frame)
            .map_err(|error| LabError::Capture(Box::new(error)))
    }

    /// Returns the candidate only after its image succeeds. Both the parent
    /// snapshot and the previous frame remain available if capture fails.
    pub fn advance(
        &mut self,
        parent: &Snapshot,
        action: Action,
        frame: &mut GrayFrame,
    ) -> Result<Transition, LabError> {
        let transition = self.world.step(parent, action).map_err(LabError::World)?;
        self.capture(&transition.next, frame)?;
        Ok(transition)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DepthLabel {
    Surface { axial_map_units: f64 },
    Miss,
}

/// Trusted evaluator. Center-ray range equals axial depth along the eye's
/// forward direction. Labels are separate from the sensor frame.
pub struct Evaluator<'a> {
    world: &'a World,
    rays: WorldRaycaster<'a>,
}

impl Evaluator<'_> {
    pub fn center_depth(&mut self, state: &Snapshot, range: f64) -> Result<DepthLabel, LabError> {
        let pose = self.world.eye_pose(state).map_err(LabError::World)?;
        let ray = Ray::new(render_vec(pose.position), render_vec(pose.forward), range)
            .map_err(LabError::Camera)?;
        let hit = self.rays.first_hit(ray).map_err(LabError::Evaluation)?;
        Ok(match hit {
            Some(axial_map_units) => DepthLabel::Surface { axial_map_units },
            None => DepthLabel::Miss,
        })
    }
}

/// Adapts the renderer's bounded ray to the engine's exact point segment.
pub struct WorldRaycaster<'a>(PointQueries<'a>);

impl Raycaster for WorldRaycaster<'_> {
    type Error = TraceError;

    fn first_hit(&mut self, ray: Ray) -> Result<Option<f64>, TraceError> {
        let RenderVec(x, y, z) = ray.origin();
        let RenderVec(end_x, end_y, end_z) = ray.point_at(ray.limit());
        let from = Vec3::new(x, y, z);
        let to = Vec3::new(end_x, end_y, end_z);
        self.0.first_solid(from, to).map(|hit| hit.map(|fraction| fraction * ray.limit()))
    }
}

fn render_vec(vector: Vec3) -> RenderVec {
    RenderVec(vector.x, vector.y, vector.z)
}
