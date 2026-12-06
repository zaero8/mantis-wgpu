use crate::Vec3;
use std::{collections::HashSet, error::Error, fmt, sync::Arc};

const BSP_HEADER_BYTES: usize = 124;
const MAX_GRAPH_DEPTH: u16 = 256;
const DIST_EPSILON: f64 = 0.03125;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BspError {
    Header,
    Lump(usize),
    MissingWorldModel,
    InlineModels(usize),
    InvalidEntities(usize),
    LeafReference,
    MissingHull1,
    NodeReference,
    PlaneReference,
    InvalidPlane,
    UnsupportedContents(i32),
    Cycle,
    GraphDepth,
}

impl fmt::Display for BspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Header => f.write_str("expected a version-29 BSP header"),
            Self::Lump(index) => write!(f, "invalid BSP lump {index}"),
            Self::MissingWorldModel => f.write_str("BSP has no world model"),
            Self::InlineModels(count) => write!(f, "BSP has {count} inline models; explicit world-only mode is required"),
            Self::InvalidEntities(offset) => write!(f, "malformed BSP entity text near byte {offset}"),
            Self::LeafReference => f.write_str("point BSP references an invalid leaf"),
            Self::MissingHull1 => f.write_str("world model has no compiled hull-1 clipnode root"),
            Self::NodeReference => f.write_str("BSP tree references an invalid node"),
            Self::PlaneReference => f.write_str("BSP tree references an invalid plane"),
            Self::InvalidPlane => f.write_str("BSP tree has a nonfinite or non-unit plane"),
            Self::UnsupportedContents(code) => write!(f, "unsupported BSP contents {code}"),
            Self::Cycle => f.write_str("cycle in a BSP tree"),
            Self::GraphDepth => f.write_str("BSP tree exceeds the traversal depth limit"),
        }
    }
}

impl Error for BspError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceError {
    InvalidSegment,
    Arithmetic,
    WorkLimit,
}

impl fmt::Display for TraceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSegment => f.write_str("BSP trace has an invalid segment"),
            Self::Arithmetic => f.write_str("BSP trace arithmetic is nonfinite"),
            Self::WorkLimit => f.write_str("BSP trace exceeded its traversal budget"),
        }
    }
}

impl Error for TraceError {}

#[derive(Clone, Copy)]
enum Edge {
    Node(usize),
    Empty,
    Solid,
}

impl Edge {
    fn decode(raw: i32) -> Result<Self, BspError> {
        match raw {
            -2 => Ok(Self::Solid),
            -15..=-1 => Ok(Self::Empty),
            index if index >= 0 => Ok(Self::Node(index as usize)),
            contents => Err(BspError::UnsupportedContents(contents)),
        }
    }
}

#[derive(Clone, Copy)]
struct Node {
    plane: i32,
    children: [i32; 2],
}

#[derive(Clone, Copy)]
struct Plane {
    normal: Vec3,
    distance: f64,
}

impl Plane {
    fn signed_distance(self, point: Vec3) -> Result<f64, TraceError> {
        let distance = self.normal.dot(point) - self.distance;
        match distance.is_finite() {
            true => Ok(distance),
            false => Err(TraceError::Arithmetic),
        }
    }
}

#[derive(Clone, Copy)]
enum Mark {
    Unseen,
    Visiting,
    Done(u16),
}

enum Visit {
    Enter(usize),
    Exit(usize),
}

pub(crate) struct Hull {
    planes: Arc<[Plane]>,
    nodes: Vec<Node>,
    root: Edge,
}

fn signed32(bytes: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(bytes[at..at + 4].try_into().expect("validated record stride"))
}

fn signed16(bytes: &[u8], at: usize) -> i32 {
    i16::from_le_bytes(bytes[at..at + 2].try_into().expect("validated record stride")).into()
}

fn float32(bytes: &[u8], at: usize) -> f64 {
    f64::from(f32::from_bits(signed32(bytes, at) as u32))
}

fn lump(bytes: &[u8], index: usize, stride: usize, limit: usize) -> Result<&[u8], BspError> {
    let at = 4 + index * 8;
    let error = BspError::Lump(index);
    let start = usize::try_from(signed32(bytes, at)).map_err(|_| error)?;
    let length = usize::try_from(signed32(bytes, at + 4)).map_err(|_| error)?;
    let end = start.checked_add(length).ok_or(error)?;
    if (length > 0 && start < BSP_HEADER_BYTES) || length % stride != 0 || length / stride > limit {
        return Err(error);
    }
    bytes.get(start..end).ok_or(error)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum InlinePolicy {
    #[default]
    Reject,
    WorldOnly,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapSpawn {
    pub position: Vec3,
    pub yaw: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MapInfo {
    pub inline_models: usize,
    pub player_start: Option<MapSpawn>,
}

pub(crate) struct MapGeometry {
    pub collision: Hull,
    pub point: Result<Hull, BspError>,
    pub info: MapInfo,
}

impl MapGeometry {
    pub(crate) fn prepare(bytes: &[u8], inline: InlinePolicy) -> Result<Self, BspError> {
        if bytes.len() < BSP_HEADER_BYTES || signed32(bytes, 0) != 29 {
            return Err(BspError::Header);
        }
        let models = lump(bytes, 14, 64, 256)?;
        let world = models.get(..64).ok_or(BspError::MissingWorldModel)?;
        let inline_models = models.len() / 64 - 1;
        if inline == InlinePolicy::Reject && inline_models != 0 {
            return Err(BspError::InlineModels(inline_models));
        }

        let planes: Arc<[Plane]> = lump(bytes, 1, 20, 65_536)?
            .chunks_exact(20)
            .map(|record| Plane {
                normal: Vec3::new(float32(record, 0), float32(record, 8), -float32(record, 4)),
                distance: float32(record, 12),
            })
            .collect::<Vec<_>>()
            .into();
        let clip_root = signed32(world, 40);
        if clip_root < 0 {
            return Err(BspError::MissingHull1);
        }
        let clipnodes = lump(bytes, 9, 8, 32_768)?
            .chunks_exact(8)
            .map(|record| Node {
                plane: signed32(record, 0),
                children: [signed16(record, 4), signed16(record, 6)],
            })
            .collect();
        let collision = Hull::build(Arc::clone(&planes), clipnodes, clip_root)?;
        let point = point_tree(bytes, planes, signed32(world, 36));
        let entity_text = lump(bytes, 0, 1, 4 * 1024 * 1024)?;
        let player_start = crate::entities::player_start(entity_text)?;
        Ok(Self { collision, point, info: MapInfo { inline_models, player_start } })
    }
}

fn point_tree(bytes: &[u8], planes: Arc<[Plane]>, root: i32) -> Result<Hull, BspError> {
    let leaf_data = lump(bytes, 10, 28, 32_768)?;
    let leaves: Vec<_> = leaf_data.chunks_exact(28).map(|leaf| signed32(leaf, 0)).collect();
    let resolve = |child: i32| -> Result<i32, BspError> {
        if child >= 0 {
            return Ok(child);
        }
        let code = *leaves.get((!child) as usize).ok_or(BspError::LeafReference)?;
        if code >= 0 {
            return Err(BspError::UnsupportedContents(code));
        }
        Ok(code)
    };
    let nodes = lump(bytes, 5, 24, 32_768)?
        .chunks_exact(24)
        .map(|record| {
            Ok(Node {
                plane: signed32(record, 0),
                children: [resolve(signed16(record, 4))?, resolve(signed16(record, 6))?],
            })
        })
        .collect::<Result<Vec<_>, BspError>>()?;
    Hull::build(planes, nodes, resolve(root)?)
}

impl Hull {
    fn build(planes: Arc<[Plane]>, nodes: Vec<Node>, root: i32) -> Result<Self, BspError> {
        let root = Edge::decode(root)?;
        let hull = Self { planes, nodes, root };
        if let Edge::Node(index) = root {
            hull.validate(index)?;
        }
        Ok(hull)
    }

    fn validate(&self, root: usize) -> Result<(), BspError> {
        let mut marks = vec![Mark::Unseen; self.nodes.len()];
        let mut stack = vec![Visit::Enter(root)];
        while let Some(visit) = stack.pop() {
            match visit {
                Visit::Enter(index) => {
                    let node = *self.nodes.get(index).ok_or(BspError::NodeReference)?;
                    match marks[index] {
                        Mark::Done(_) => continue,
                        Mark::Visiting => return Err(BspError::Cycle),
                        Mark::Unseen => {}
                    }
                    let plane = self.planes.get(node.plane as usize).ok_or(BspError::PlaneReference)?;
                    if !plane.normal.is_finite() || !plane.distance.is_finite()
                        || (plane.normal.length_squared() - 1.0).abs() > 0.002
                    {
                        return Err(BspError::InvalidPlane);
                    }
                    marks[index] = Mark::Visiting;
                    stack.push(Visit::Exit(index));
                    for child in node.children {
                        match Edge::decode(child)? {
                            Edge::Node(index) => stack.push(Visit::Enter(index)),
                            Edge::Empty | Edge::Solid => {}
                        }
                    }
                }
                Visit::Exit(index) => {
                    let mut height = 0;
                    for child in self.nodes[index].children {
                        match Edge::decode(child)? {
                            Edge::Node(child) => match marks[child] {
                                Mark::Done(depth) => height = height.max(depth),
                                Mark::Unseen | Mark::Visiting => unreachable!("DFS validates children first"),
                            },
                            Edge::Empty | Edge::Solid => {}
                        }
                    }
                    if height >= MAX_GRAPH_DEPTH {
                        return Err(BspError::GraphDepth);
                    }
                    marks[index] = Mark::Done(height + 1);
                }
            }
        }
        Ok(())
    }

    fn branch(&self, index: usize) -> (Plane, [Edge; 2]) {
        let node = self.nodes[index];
        (
            self.planes[node.plane as usize],
            node.children.map(|child| Edge::decode(child).expect("validated reachable child")),
        )
    }

    pub(crate) fn occupied(&self, point: Vec3) -> Result<bool, TraceError> {
        self.occupied_from(self.root, point)
    }

    fn occupied_from(&self, mut edge: Edge, point: Vec3) -> Result<bool, TraceError> {
        loop {
            match edge {
                Edge::Empty => return Ok(false),
                Edge::Solid => return Ok(true),
                Edge::Node(index) => {
                    let (plane, [front, back]) = self.branch(index);
                    edge = if plane.signed_distance(point)? >= 0.0 { front } else { back };
                }
            }
        }
    }

    pub(crate) fn trace(&self, from: Vec3, to: Vec3) -> Result<Trace, TraceError> {
        if !from.is_finite() || !to.is_finite() || !(to - from).is_finite() {
            return Err(TraceError::InvalidSegment);
        }
        let start_solid = self.occupied(from)?;
        let segment = Segment { a: from, b: to, first: 0.0, last: 1.0 };
        let mut walk = HullWalk {
            hull: self,
            saw_empty: false,
            impact: None,
            budget: 1024 + 16 * self.nodes.len(),
        };
        walk.visit(self.root, segment)?;
        let fraction = walk.impact.map_or(1.0, |hit| hit.fraction);
        Ok(Trace {
            end: from.lerp(to, fraction),
            start_solid,
            all_solid: !walk.saw_empty,
            normal: walk.impact.map(|hit| hit.normal),
        })
    }
}

pub(crate) struct Trace {
    pub end: Vec3,
    pub start_solid: bool,
    pub all_solid: bool,
    pub normal: Option<Vec3>,
}

#[derive(Clone, Copy)]
struct Segment {
    a: Vec3,
    b: Vec3,
    first: f64,
    last: f64,
}

impl Segment {
    fn at(self, fraction: f64) -> (Vec3, f64) {
        (self.a.lerp(self.b, fraction), self.first + (self.last - self.first) * fraction)
    }
}

#[derive(Clone, Copy)]
struct Impact {
    fraction: f64,
    normal: Vec3,
}

struct HullWalk<'a> {
    hull: &'a Hull,
    saw_empty: bool,
    impact: Option<Impact>,
    budget: usize,
}

impl HullWalk<'_> {
    // The boolean says whether the caller should continue along the sweep.
    fn visit(&mut self, edge: Edge, segment: Segment) -> Result<bool, TraceError> {
        self.budget = self.budget.checked_sub(1).ok_or(TraceError::WorkLimit)?;
        let index = match edge {
            Edge::Node(index) => index,
            Edge::Empty => {
                self.saw_empty = true;
                return Ok(true);
            }
            Edge::Solid => return Ok(true),
        };
        let (plane, [front, back]) = self.hull.branch(index);
        let a = plane.signed_distance(segment.a)?;
        let b = plane.signed_distance(segment.b)?;
        if a >= 0.0 && b >= 0.0 {
            return self.visit(front, segment);
        }
        if a < 0.0 && b < 0.0 {
            return self.visit(back, segment);
        }

        let (near, far, sign) = if a >= 0.0 { (front, back, 1.0) } else { (back, front, -1.0) };
        let denominator = a - b;
        if !denominator.is_finite() {
            return Err(TraceError::Arithmetic);
        }
        let local = ((a - sign * DIST_EPSILON) / denominator).clamp(0.0, 1.0);
        let (middle, fraction) = segment.at(local);
        let before = Segment { b: middle, last: fraction, ..segment };
        if !self.visit(near, before)? {
            return Ok(false);
        }
        if !self.hull.occupied_from(far, middle)? {
            let after = Segment { a: middle, first: fraction, ..segment };
            return self.visit(far, after);
        }
        if self.saw_empty {
            // Preserve EVO's bounded backout along the local segment.
            let mut impact = fraction;
            for attempt in 0..=10 {
                let candidate = local - 0.1 * f64::from(attempt);
                if candidate < 0.0 {
                    break;
                }
                let (point, fraction) = segment.at(candidate);
                impact = fraction;
                if !self.hull.occupied(point)? {
                    break;
                }
            }
            if impact < 1.0 {
                self.impact = Some(Impact { fraction: impact, normal: plane.normal * sign });
            }
        }
        Ok(false)
    }
}

struct PointSpan {
    edge: Edge,
    from: f64,
    to: f64,
}

/// Unexpanded point visibility. A worker reuses its traversal storage.
pub struct PointQueries<'a> {
    hull: &'a Hull,
    pending: Vec<PointSpan>,
    visited: HashSet<(usize, u64, u64)>,
}

impl<'a> PointQueries<'a> {
    pub(crate) fn new(hull: &'a Hull) -> Self {
        Self { hull, pending: Vec::new(), visited: HashSet::new() }
    }

    /// First solid contact as a fraction of a finite, nonzero segment.
    pub fn first_solid(&mut self, start: Vec3, end: Vec3) -> Result<Option<f64>, TraceError> {
        let delta = end - start;
        if !start.is_finite() || !end.is_finite() || !delta.is_finite() || delta == Vec3::ZERO {
            return Err(TraceError::InvalidSegment);
        }
        self.pending.clear();
        self.visited.clear();
        self.pending.push(PointSpan { edge: self.hull.root, from: 0.0, to: 1.0 });
        let mut nearest: Option<f64> = None;
        let mut remaining = 1024 + 16 * self.hull.nodes.len();
        while let Some(PointSpan { edge, from, to }) = self.pending.pop() {
            if nearest.is_some_and(|hit| from >= hit) {
                continue;
            }
            let index = match edge {
                Edge::Empty => continue,
                Edge::Solid => {
                    nearest = Some(from);
                    continue;
                }
                Edge::Node(index) => index,
            };
            // A solid boundary can send the same interval down two paths
            // that rejoin. The node and interval determine the whole query
            // from that point, so charge the budget once per distinct span.
            if !self.visited.insert((index, from.to_bits(), to.to_bits())) {
                continue;
            }
            remaining = remaining.checked_sub(1).ok_or(TraceError::WorkLimit)?;
            let (plane, [front, back]) = self.hull.branch(index);
            let a = plane.signed_distance(start + delta * from)?;
            let b = plane.signed_distance(start + delta * to)?;
            if a > 0.0 && b > 0.0 {
                self.pending.push(PointSpan { edge: front, from, to });
            } else if a < 0.0 && b < 0.0 {
                self.pending.push(PointSpan { edge: back, from, to });
            } else if a == 0.0 && b == 0.0 {
                self.pending.push(PointSpan { edge: back, from, to });
                self.pending.push(PointSpan { edge: front, from, to });
            } else {
                let split = if a == 0.0 {
                    from
                } else if b == 0.0 {
                    to
                } else {
                    let scale = a.abs().max(b.abs());
                    let near = a.abs() / scale;
                    let far = b.abs() / scale;
                    (from + (to - from) * (near / (near + far))).clamp(from, to)
                };
                let (near, far) = if a > 0.0 || (a == 0.0 && b < 0.0) {
                    (front, back)
                } else {
                    (back, front)
                };
                self.pending.push(PointSpan { edge: far, from: split, to });
                self.pending.push(PointSpan { edge: near, from, to: split });
            }
        }
        Ok(nearest)
    }
}

#[cfg(test)]
mod point_tests {
    use super::*;

    #[test]
    fn coplanar_bsp_joins_process_each_span_once_per_ray() {
        let planes = vec![
            Plane { normal: Vec3::UP, distance: 0.0 },
            Plane { normal: Vec3::new(1.0, 0.0, 0.0), distance: 4.0 },
        ];
        let mut nodes = vec![Node { plane: 1, children: [-2, -1] }];
        let mut root = 0;
        for _ in 0..18 {
            let front = nodes.len() as i32;
            nodes.push(Node { plane: 0, children: [root, -1] });
            let back = nodes.len() as i32;
            nodes.push(Node { plane: 0, children: [-1, root] });
            root = nodes.len() as i32;
            nodes.push(Node { plane: 0, children: [front, back] });
        }
        let hull = Hull::build(planes.into(), nodes, root).unwrap();
        let mut rays = PointQueries::new(&hull);
        assert_eq!(rays.first_solid(Vec3::ZERO, Vec3::new(8.0, 0.0, 0.0)), Ok(Some(0.5)));
        assert_eq!(rays.first_solid(Vec3::ZERO, Vec3::new(2.0, 0.0, 0.0)), Ok(None));
    }
}
