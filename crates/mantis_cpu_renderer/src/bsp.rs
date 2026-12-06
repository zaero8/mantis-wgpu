//! First-solid point queries over the static BSP29 world tree (headnode 0).

use crate::{Ray, Raycaster, Vec3};
use std::{error::Error, fmt};

const HEADER_BYTES: usize = 4 + 15 * 8;
const MAX_NODES: usize = 32_768;
const MAX_PLANES: usize = 65_536;
const MAX_LEAVES: usize = 32_768;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BspError {
    Header,
    Lump(usize),
    WorldModel,
    Reference,
    Cycle,
    Plane,
    Contents(i32),
    QueryArithmetic,
    QueryBudget,
}

impl fmt::Display for BspError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Header => f.write_str("expected a version 29 BSP header"),
            Self::Lump(index) => write!(f, "invalid BSP lump {index}"),
            Self::WorldModel => f.write_str("expected exactly one static world model"),
            Self::Reference => f.write_str("invalid node, plane or leaf reference"),
            Self::Cycle => f.write_str("cycle in the BSP world tree"),
            Self::Plane => f.write_str("invalid BSP plane"),
            Self::Contents(code) => write!(f, "unsupported visible leaf contents {code}"),
            Self::QueryArithmetic => f.write_str("invalid ray and plane arithmetic"),
            Self::QueryBudget => f.write_str("BSP ray traversal exceeded its work limit"),
        }
    }
}

impl Error for BspError {}

struct Plane {
    normal: Vec3,
    distance: f64,
}

struct Node {
    plane: usize,
    children: [i32; 2],
}

pub struct BspWorld {
    planes: Vec<Plane>,
    nodes: Vec<Node>,
    leaves: Vec<i32>,
    root: i32,
}

fn i32_at(bytes: &[u8], offset: usize) -> i32 {
    i32::from_le_bytes(bytes[offset..offset + 4].try_into().expect("record has four bytes"))
}

fn i16_at(bytes: &[u8], offset: usize) -> i32 {
    i16::from_le_bytes(bytes[offset..offset + 2].try_into().expect("record has two bytes")).into()
}

fn f32_at(bytes: &[u8], offset: usize) -> f64 {
    f32::from_bits(i32_at(bytes, offset) as u32).into()
}

fn lump(
    bytes: &[u8],
    index: usize,
    stride: usize,
    max_records: usize,
) -> Result<&[u8], BspError> {
    let bad = BspError::Lump(index);
    let directory = 4 + index * 8;
    let offset = usize::try_from(i32_at(bytes, directory)).map_err(|_| bad)?;
    let length = usize::try_from(i32_at(bytes, directory + 4)).map_err(|_| bad)?;
    if (length != 0 && offset < HEADER_BYTES) || length % stride != 0 || length / stride > max_records {
        return Err(bad);
    }
    let end = offset.checked_add(length).ok_or(bad)?;
    bytes.get(offset..end).ok_or(bad)
}

impl BspWorld {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BspError> {
        if bytes.len() < HEADER_BYTES || i32_at(bytes, 0) != 29 {
            return Err(BspError::Header);
        }
        let models = lump(bytes, 14, 64, 256)?;
        if models.len() != 64 {
            return Err(BspError::WorldModel);
        }
        let root = i32_at(models, 36);
        let planes = lump(bytes, 1, 20, MAX_PLANES)?
            .chunks_exact(20)
            .map(|record| Plane {
                normal: Vec3(f32_at(record, 0), f32_at(record, 8), -f32_at(record, 4)),
                distance: f32_at(record, 12),
            })
            .collect();
        let nodes = lump(bytes, 5, 24, MAX_NODES)?
            .chunks_exact(24)
            .map(|record| {
                let plane = usize::try_from(i32_at(record, 0)).map_err(|_| BspError::Reference)?;
                Ok(Node { plane, children: [i16_at(record, 4), i16_at(record, 6)] })
            })
            .collect::<Result<Vec<_>, BspError>>()?;
        let leaves = lump(bytes, 10, 28, MAX_LEAVES)?
            .chunks_exact(28)
            .map(|record| i32_at(record, 0))
            .collect();
        let world = Self { planes, nodes, leaves, root };
        world.validate()?;
        Ok(world)
    }

    fn leaf_index(child: i32) -> usize {
        (!child) as usize
    }

    fn validate(&self) -> Result<(), BspError> {
        let mut marks = vec![0; self.nodes.len()];
        let mut pending = vec![(self.root, false)];
        while let Some((child, leaving)) = pending.pop() {
            if child < 0 {
                match self.leaves.get(Self::leaf_index(child)).copied() {
                    Some(-1 | -2) => continue,
                    Some(contents) => return Err(BspError::Contents(contents)),
                    None => return Err(BspError::Reference),
                }
            }
            let index = child as usize;
            let node = self.nodes.get(index).ok_or(BspError::Reference)?;
            if leaving {
                marks[index] = 2;
                continue;
            }
            match marks[index] {
                2 => continue,
                1 => return Err(BspError::Cycle),
                _ => {}
            }
            let plane = self.planes.get(node.plane).ok_or(BspError::Reference)?;
            if plane.normal.unit().is_none() || !plane.distance.is_finite() {
                return Err(BspError::Plane);
            }
            marks[index] = 1;
            pending.push((child, true));
            pending.push((node.children[1], false));
            pending.push((node.children[0], false));
        }
        Ok(())
    }

    /// A query worker with its own reusable traversal scratch space.
    pub fn raycaster(&self) -> BspRaycaster<'_> {
        BspRaycaster { world: self, pending: Vec::new() }
    }
}

struct Segment {
    child: i32,
    from: f64,
    to: f64,
}

pub struct BspRaycaster<'a> {
    world: &'a BspWorld,
    pending: Vec<Segment>,
}

impl Raycaster for BspRaycaster<'_> {
    type Error = BspError;

    fn first_hit(&mut self, ray: Ray) -> Result<Option<f64>, BspError> {
        self.pending.clear();
        self.pending.push(Segment { child: self.world.root, from: 0.0, to: ray.limit() });
        let mut nearest: Option<f64> = None;
        let mut budget = (1024 + 16 * self.world.nodes.len()).min(1_000_000);

        while let Some(Segment { child, from, to }) = self.pending.pop() {
            budget = budget.checked_sub(1).ok_or(BspError::QueryBudget)?;
            if nearest.is_some_and(|hit| from >= hit) {
                continue;
            }
            if child < 0 {
                if self.world.leaves[BspWorld::leaf_index(child)] == -2 {
                    nearest = Some(from);
                }
                continue;
            }

            let node = &self.world.nodes[child as usize];
            let plane = &self.world.planes[node.plane];
            let a = plane.normal.dot(ray.point_at(from)) - plane.distance;
            let b = plane.normal.dot(ray.point_at(to)) - plane.distance;
            if !a.is_finite() || !b.is_finite() {
                return Err(BspError::QueryArithmetic);
            }
            let [front, back] = node.children;

            if a > 0.0 && b > 0.0 {
                self.pending.push(Segment { child: front, from, to });
            } else if a < 0.0 && b < 0.0 {
                self.pending.push(Segment { child: back, from, to });
            } else if a == 0.0 && b == 0.0 {
                // Coplanar intervals overlap. Consider both sides and keep
                // the minimum hit, even if the first visited side has a hit.
                self.pending.push(Segment { child: back, from, to });
                self.pending.push(Segment { child: front, from, to });
            } else {
                let split = if a == 0.0 {
                    from
                } else if b == 0.0 {
                    to
                } else {
                    // Opposite signs. Scale the magnitudes before adding to
                    // avoid overflow for large finite endpoint distances.
                    let scale = a.abs().max(b.abs());
                    let near = a.abs() / scale;
                    let far = b.abs() / scale;
                    (from + (to - from) * (near / (near + far))).clamp(from, to)
                };
                let front_is_first = a > 0.0 || (a == 0.0 && b < 0.0);
                let (near, far) = if front_is_first { (front, back) } else { (back, front) };
                self.pending.push(Segment { child: far, from: split, to });
                self.pending.push(Segment { child: near, from, to: split });
            }
        }
        Ok(nearest)
    }
}
