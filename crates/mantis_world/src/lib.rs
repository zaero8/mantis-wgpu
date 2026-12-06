//! Fixed-tick physical authority for the static, single-body Mantis world.

mod bsp;
mod entities;
mod math;
mod movement;

pub use bsp::{BspError, InlinePolicy, MapInfo, MapSpawn, PointQueries, TraceError};
pub use math::Vec3;

use bsp::{Hull, MapGeometry};
use std::{error::Error, f64::consts::PI, fmt, sync::Arc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Negative,
    Neutral,
    Positive,
}

impl Axis {
    fn factor(self) -> f64 {
        match self {
            Self::Negative => -1.0,
            Self::Neutral => 0.0,
            Self::Positive => 1.0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Left,
    Right,
}

/// One tick of semantic input. Positive strafe is right.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Wait,
    Move { forward: Axis, strafe: Axis },
    Turn(Side),
    Jump { forward: Axis, strafe: Axis },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Grounding {
    Grounded,
    Airborne,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Resolution {
    Completed,
    BlockedInSolid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpOutcome {
    NotRequested,
    Started,
    DeniedAirborne,
    BlockedInSolid,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BodyState {
    pub position: Vec3,
    pub velocity: Vec3,
    pub yaw: f64,
    pub grounding: Grounding,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Contacts {
    pub floor: Option<Vec3>,
    pub wall: Option<Vec3>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    pub requested_world: Vec3,
    pub achieved_world: Vec3,
    /// Body-relative map units in the pre-tick basis, ordered forward, up, right.
    pub achieved_body: Vec3,
    pub yaw_delta: f64,
    pub contacts: Contacts,
    pub resolution: Resolution,
    pub jump: JumpOutcome,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EyePose {
    pub position: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
}

#[derive(Clone, Copy, Debug)]
pub struct WorldConfig {
    pub tick_hz: u32,
    pub walk_speed: f64,
    pub gravity: f64,
    pub max_fall_speed: f64,
    pub walkable_normal_y: f64,
    pub step_height: f64,
    pub jump_speed: f64,
    pub turn_radians: f64,
    /// Relative to the hull-1 actor origin, which sits 24 units above its feet.
    pub eye_offset: f64,
}

impl Default for WorldConfig {
    fn default() -> Self {
        Self {
            tick_hz: 30,
            walk_speed: 76.8,
            gravity: 800.0,
            max_fall_speed: 2000.0,
            walkable_normal_y: 0.7,
            step_height: 18.0,
            jump_speed: 270.0,
            turn_radians: PI / 24.0,
            eye_offset: 22.0,
        }
    }
}

impl WorldConfig {
    fn validate(self) -> Result<(), WorldError> {
        if self.tick_hz == 0 {
            return Err(WorldError::InvalidConfig("tick_hz"));
        }
        for (field, value, minimum, maximum) in [
            ("walk_speed", self.walk_speed, 0.0, f64::MAX),
            ("gravity", self.gravity, 0.0, f64::MAX),
            ("max_fall_speed", self.max_fall_speed, f64::MIN_POSITIVE, f64::MAX),
            ("walkable_normal_y", self.walkable_normal_y, f64::MIN_POSITIVE, 1.0),
            ("step_height", self.step_height, 0.0, f64::MAX),
            ("jump_speed", self.jump_speed, f64::MIN_POSITIVE, f64::MAX),
            ("turn_radians", self.turn_radians, f64::MIN_POSITIVE, PI),
            ("eye_offset", self.eye_offset, -24.0, 32.0),
        ] {
            if !(minimum..=maximum).contains(&value) {
                return Err(WorldError::InvalidConfig(field));
            }
        }
        Ok(())
    }

    pub(crate) fn tick_seconds(self) -> f64 {
        f64::from(self.tick_hz).recip()
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum WorldError {
    InvalidConfig(&'static str),
    InvalidSpawn,
    OccupiedSpawn,
    ForeignSnapshot,
    TickOverflow,
    Trace(TraceError),
}

impl fmt::Display for WorldError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(field) => write!(f, "invalid world configuration field {field}"),
            Self::InvalidSpawn => f.write_str("spawn pose is nonfinite"),
            Self::OccupiedSpawn => f.write_str("spawn position intersects compiled hull 1"),
            Self::ForeignSnapshot => f.write_str("snapshot belongs to another world instance"),
            Self::TickOverflow => f.write_str("fixed-tick index overflow"),
            Self::Trace(error) => write!(f, "physical query failed: {error}"),
        }
    }
}

impl Error for WorldError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Trace(error) => Some(error),
            _ => None,
        }
    }
}

impl From<TraceError> for WorldError {
    fn from(error: TraceError) -> Self {
        Self::Trace(error)
    }
}

struct SceneData {
    source: Arc<[u8]>,
    geometry: MapGeometry,
}

#[derive(Clone)]
pub struct PreparedScene(Arc<SceneData>);

impl PreparedScene {
    /// Prepares both world query roots. A collision-only map remains useful
    /// for physics, while point_queries returns any point-root problem.
    pub fn from_bsp(bytes: impl Into<Arc<[u8]>>) -> Result<Self, BspError> {
        Self::from_bsp_with_policy(bytes, InlinePolicy::Reject)
    }

    pub fn from_bsp_with_policy(
        bytes: impl Into<Arc<[u8]>>,
        inline: InlinePolicy,
    ) -> Result<Self, BspError> {
        let source = bytes.into();
        let geometry = MapGeometry::prepare(&source, inline)?;
        Ok(Self(Arc::new(SceneData { source, geometry })))
    }

    pub fn info(&self) -> MapInfo {
        self.0.geometry.info
    }

    pub fn point_queries(&self) -> Result<PointQueries<'_>, BspError> {
        self.0.geometry.point.as_ref().map(PointQueries::new).map_err(|&error| error)
    }

    pub fn source_bytes(&self) -> &[u8] {
        &self.0.source
    }

    pub fn instantiate(&self, config: WorldConfig) -> Result<World, WorldError> {
        config.validate()?;
        Ok(World { scene: self.clone(), config, owner: Arc::new(WorldIdentity) })
    }
}

#[derive(Debug)]
struct WorldIdentity;

pub struct World {
    scene: PreparedScene,
    config: WorldConfig,
    owner: Arc<WorldIdentity>,
}

/// The only public construction path is World::spawn or a valid World::step.
/// Copies of its physical data can be inspected through BodyState.
#[derive(Clone, Debug)]
pub struct Snapshot {
    owner: Arc<WorldIdentity>,
    tick: u64,
    body: BodyState,
}

impl Snapshot {
    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn body(&self) -> BodyState {
        self.body
    }
}

#[derive(Debug)]
pub struct Transition {
    pub next: Snapshot,
    pub motion: Motion,
}

impl World {
    pub fn config(&self) -> WorldConfig {
        self.config
    }

    fn hull(&self) -> &Hull {
        &self.scene.0.geometry.collision
    }

    fn check_owner(&self, state: &Snapshot) -> Result<(), WorldError> {
        if Arc::ptr_eq(&self.owner, &state.owner) {
            Ok(())
        } else {
            Err(WorldError::ForeignSnapshot)
        }
    }

    pub fn spawn(&self, position: Vec3, yaw: f64) -> Result<Snapshot, WorldError> {
        if !position.is_finite() || !yaw.is_finite() {
            return Err(WorldError::InvalidSpawn);
        }
        if self.hull().occupied(position)? {
            return Err(WorldError::OccupiedSpawn);
        }
        let grounding = movement::initial_grounding(self.hull(), position, &self.config)?;
        let body = BodyState { position, yaw: wrap_yaw(yaw), velocity: Vec3::ZERO, grounding };
        Ok(Snapshot { owner: Arc::clone(&self.owner), tick: 0, body })
    }

    pub fn eye_pose(&self, state: &Snapshot) -> Result<EyePose, WorldError> {
        self.check_owner(state)?;
        let (forward, _) = basis(state.body.yaw);
        Ok(EyePose {
            position: state.body.position + Vec3::UP * self.config.eye_offset,
            forward,
            up: Vec3::UP,
        })
    }

    pub fn step(&self, from: &Snapshot, action: Action) -> Result<Transition, WorldError> {
        self.check_owner(from)?;
        let tick = from.tick.checked_add(1).ok_or(WorldError::TickOverflow)?;
        let (forward_axis, strafe_axis, yaw_delta, wants_jump) = match action {
            Action::Wait => (Axis::Neutral, Axis::Neutral, 0.0, false),
            Action::Move { forward, strafe } => (forward, strafe, 0.0, false),
            Action::Jump { forward, strafe } => (forward, strafe, 0.0, true),
            Action::Turn(Side::Left) => (Axis::Neutral, Axis::Neutral, self.config.turn_radians, false),
            Action::Turn(Side::Right) => (Axis::Neutral, Axis::Neutral, -self.config.turn_radians, false),
        };
        let (forward, right) = basis(from.body.yaw);
        let direction = forward * forward_axis.factor() + right * strafe_axis.factor();
        let scale = (self.config.walk_speed * self.config.tick_seconds())
            / direction.length_squared().sqrt().max(1.0);
        let requested = direction * scale;
        let yaw = if yaw_delta == 0.0 { from.body.yaw } else { wrap_yaw(from.body.yaw + yaw_delta) };
        let solved = movement::advance(self.hull(), from.body, requested, yaw, wants_jump, &self.config)?;
        let achieved = solved.body.position - from.body.position;
        let motion = Motion {
            requested_world: requested,
            achieved_world: achieved,
            achieved_body: Vec3::new(achieved.dot(forward), achieved.y, achieved.dot(right)),
            yaw_delta,
            contacts: solved.contacts,
            resolution: solved.resolution,
            jump: solved.jump,
        };
        Ok(Transition {
            next: Snapshot { owner: Arc::clone(&self.owner), tick, body: solved.body },
            motion,
        })
    }
}

fn wrap_yaw(angle: f64) -> f64 {
    (angle + PI).rem_euclid(2.0 * PI) - PI
}

fn basis(yaw: f64) -> (Vec3, Vec3) {
    let (sin, cos) = yaw.sin_cos();
    (Vec3::new(cos, 0.0, -sin), Vec3::new(sin, 0.0, cos))
}

#[cfg(test)]
mod tests;
