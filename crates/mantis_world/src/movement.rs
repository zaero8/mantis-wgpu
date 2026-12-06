use crate::bsp::{Hull, TraceError};
use crate::{BodyState, Contacts, Grounding, JumpOutcome, Resolution, Vec3, WorldConfig};

const MOTION_EPSILON: f64 = 1e-9;
const NORMAL_EPSILON: f64 = 1e-7;
const SUPPORT_PROBE: f64 = 0.125;
const MAX_BUMPS: usize = 4;

struct Slide {
    position: Vec3,
    post_motion: Vec3,
    contacts: Vec<Vec3>,
}

struct Walk {
    position: Vec3,
    contacts: Contacts,
}

pub(crate) struct Solved {
    pub body: BodyState,
    pub contacts: Contacts,
    pub resolution: Resolution,
    pub jump: JumpOutcome,
}

fn admissible(motion: Vec3, planes: &[Vec3]) -> bool {
    planes.iter().all(|plane| motion.dot(*plane) >= -NORMAL_EPSILON)
}

fn constrain(motion: Vec3, planes: &[Vec3]) -> Vec3 {
    if admissible(motion, planes) {
        return motion;
    }
    for plane in planes {
        let into = motion.dot(*plane).min(0.0);
        let candidate = motion - *plane * (into / plane.length_squared());
        if admissible(candidate, planes) {
            return candidate;
        }
    }
    if let [first, second] = planes {
        let axis = first.cross(*second);
        let squared = axis.length_squared();
        if squared > NORMAL_EPSILON {
            let candidate = axis * (motion.dot(axis) / squared);
            if admissible(candidate, planes) {
                return candidate;
            }
        }
    }
    Vec3::ZERO
}

fn slide(hull: &Hull, from: Vec3, displacement: Vec3) -> Result<Option<Slide>, TraceError> {
    let mut position = from;
    let mut remaining = displacement;
    let mut post_motion = displacement;
    let mut contacts = Vec::new();
    let mut active_planes = Vec::new();
    for bump in 0..MAX_BUMPS {
        if remaining.length_squared() <= MOTION_EPSILON * MOTION_EPSILON {
            break;
        }
        let target = position + remaining;
        let trace = hull.trace(position, target)?;
        if trace.all_solid {
            if bump == 0 {
                return Ok(None);
            }
            post_motion = Vec3::ZERO;
            break;
        }
        let progress = trace.end - position;
        position = trace.end;
        let Some(normal) = trace.normal else {
            break;
        };

        if progress.length_squared() > MOTION_EPSILON * MOTION_EPSILON {
            active_planes.clear();
        }
        if !active_planes.iter().any(|&known| normal.dot(known) >= 1.0 - NORMAL_EPSILON) {
            active_planes.push(normal);
        }
        contacts.push(normal);
        post_motion = constrain(post_motion, &active_planes);
        // The sweep endpoint is on the segment before collision backoff.
        // Project in the requested direction to recover consumed travel.
        let fraction = (progress.dot(remaining) / remaining.length_squared()).clamp(0.0, 1.0);
        remaining = constrain(remaining * (1.0 - fraction), &active_planes);
        if remaining.dot(displacement) <= MOTION_EPSILON {
            post_motion = Vec3::ZERO;
            break;
        }
    }
    if hull.occupied(position)? {
        return Ok(None);
    }
    Ok(Some(Slide { position, post_motion, contacts }))
}

fn wall_contact(slide: &Slide, config: &WorldConfig) -> Option<Vec3> {
    slide.contacts.iter().copied().find(|normal| normal.y.abs() < config.walkable_normal_y)
}

fn floor_below(
    hull: &Hull,
    from: Vec3,
    distance: f64,
    config: &WorldConfig,
) -> Result<Option<(Vec3, Vec3)>, TraceError> {
    let trace = hull.trace(from, from - Vec3::UP * distance)?;
    if trace.start_solid || trace.all_solid {
        return Ok(None);
    }
    Ok(trace.normal.filter(|normal| normal.y >= config.walkable_normal_y)
        .map(|normal| (trace.end, normal)))
}

pub(crate) fn initial_grounding(
    hull: &Hull,
    position: Vec3,
    config: &WorldConfig,
) -> Result<Grounding, TraceError> {
    Ok(if floor_below(hull, position, SUPPORT_PROBE, config)?.is_some() {
        Grounding::Grounded
    } else {
        Grounding::Airborne
    })
}

fn try_step(
    hull: &Hull,
    from: Vec3,
    horizontal: Vec3,
    baseline: Vec3,
    config: &WorldConfig,
) -> Result<Option<Walk>, TraceError> {
    let raised = hull.trace(from, from + Vec3::UP * config.step_height)?;
    let clearance = raised.end.y - from.y;
    if raised.start_solid || raised.all_solid || clearance <= MOTION_EPSILON {
        return Ok(None);
    }
    let Some(across) = slide(hull, raised.end, horizontal)? else {
        return Ok(None);
    };
    let Some((landed, floor)) = floor_below(hull, across.position, clearance, config)? else {
        return Ok(None);
    };
    let direct_progress = (baseline - from).horizontal().length_squared();
    let step_progress = (landed - from).horizontal().length_squared();
    if landed.y - from.y > config.step_height + MOTION_EPSILON
        || step_progress <= direct_progress + NORMAL_EPSILON
    {
        return Ok(None);
    }
    Ok(Some(Walk {
        position: landed,
        contacts: Contacts { floor: Some(floor), wall: wall_contact(&across, config) },
    }))
}

fn ground_walk(
    hull: &Hull,
    from: Vec3,
    horizontal: Vec3,
    config: &WorldConfig,
) -> Result<Option<Walk>, TraceError> {
    let Some(direct) = slide(hull, from, horizontal)? else {
        return Ok(None);
    };
    let wall = wall_contact(&direct, config);
    let probe_distance = config.step_height.max(SUPPORT_PROBE);
    let floor_hit = floor_below(hull, direct.position, probe_distance, config)?;
    let (position, floor) = match floor_hit {
        Some((position, normal)) => (position, Some(normal)),
        None => (direct.position, None),
    };
    if wall.is_some() && config.step_height > MOTION_EPSILON {
        if let Some(stepped) = try_step(hull, from, horizontal, position, config)? {
            return Ok(Some(stepped));
        }
    }
    Ok(Some(Walk { position, contacts: Contacts { floor, wall } }))
}

pub(crate) fn advance(
    hull: &Hull,
    state: BodyState,
    horizontal: Vec3,
    yaw: f64,
    wants_jump: bool,
    config: &WorldConfig,
) -> Result<Solved, TraceError> {
    let (jump, starting_vy) = match (wants_jump, state.grounding) {
        (false, _) => (JumpOutcome::NotRequested, state.velocity.y),
        (true, Grounding::Grounded) => (JumpOutcome::Started, config.jump_speed),
        (true, Grounding::Airborne) => (JumpOutcome::DeniedAirborne, state.velocity.y),
    };
    let dt = config.tick_seconds();
    let vy = (starting_vy - config.gravity * dt).max(-config.max_fall_speed);
    let fall = Vec3::UP * (vy * dt);
    let blocked = || Solved {
        body: BodyState { yaw, velocity: Vec3::ZERO, grounding: Grounding::Airborne, ..state },
        contacts: Contacts::default(),
        resolution: Resolution::BlockedInSolid,
        jump: if jump == JumpOutcome::Started { JumpOutcome::BlockedInSolid } else { jump },
    };

    let mut grounded_walk = None;
    if state.grounding == Grounding::Grounded && jump != JumpOutcome::Started
        && horizontal.length_squared() > MOTION_EPSILON * MOTION_EPSILON
    {
        let down = hull.trace(state.position, state.position + fall)?;
        if down.start_solid || down.all_solid {
            return Ok(blocked());
        }
        let Some(walk) = ground_walk(hull, down.end, horizontal, config)? else {
            return Ok(blocked());
        };
        grounded_walk = Some(walk);
    }

    let (position, velocity, contacts) = match grounded_walk {
        Some(Walk { position, contacts }) if contacts.floor.is_some() => {
            (position, (position - state.position).horizontal() * dt.recip(), contacts)
        }
        maybe_walk => {
            let (start, displacement) = match &maybe_walk {
                Some(walk) => (walk.position, fall),
                None => (state.position, horizontal + fall),
            };
            let Some(moved) = slide(hull, start, displacement)? else {
                return Ok(blocked());
            };
            let wall = match &maybe_walk {
                Some(walk) => walk.contacts.wall.or_else(|| wall_contact(&moved, config)),
                None => wall_contact(&moved, config),
            };
            let mut floor = moved.contacts.iter().copied()
                .find(|normal| vy <= 0.0 && normal.y >= config.walkable_normal_y);
            if floor.is_none() && vy == 0.0 && state.grounding == Grounding::Grounded {
                floor = floor_below(hull, moved.position, SUPPORT_PROBE, config)?.map(|(_, normal)| normal);
            }
            let mut velocity = moved.post_motion * dt.recip();
            if maybe_walk.is_some() {
                let achieved = (moved.position - state.position) * dt.recip();
                velocity.x = achieved.x;
                velocity.z = achieved.z;
            }
            if floor.is_some() {
                velocity.y = 0.0;
            }
            (moved.position, velocity, Contacts { floor, wall })
        }
    };
    if !position.is_finite() || !velocity.is_finite() {
        return Err(TraceError::Arithmetic);
    }
    if hull.occupied(position)? {
        return Ok(blocked());
    }
    let grounding = if contacts.floor.is_some() { Grounding::Grounded } else { Grounding::Airborne };
    Ok(Solved {
        body: BodyState { position, velocity, yaw, grounding },
        contacts,
        resolution: Resolution::Completed,
        jump,
    })
}
