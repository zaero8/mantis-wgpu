//! Prepares the static world model of a Quake BSP29 file for indexed drawing.

use std::{error::Error, fmt, ops::Range};

pub(crate) const LIGHT_PAGE: usize = 1024;
const MAX_LIGHT_PAGES: usize = 32;
const MAX_VERTICES: usize = 2_000_000;
const MAX_TEXTURE_BYTES: usize = 64 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneError {
    Header,
    Lump(usize),
    Reference(&'static str),
    Geometry,
    EmptyWorld,
    Palette,
    Budget(&'static str),
}

impl fmt::Display for SceneError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Header => f.write_str("expected a Quake BSP29 header"),
            Self::Lump(i) => write!(f, "invalid BSP29 render lump {i}"),
            Self::Reference(what) => write!(f, "invalid BSP29 {what} reference"),
            Self::Geometry => f.write_str("invalid BSP29 surface geometry or texture coordinates"),
            Self::EmptyWorld => f.write_str("world has no faces; select the CPU renderer or supply a textured BSP29 map"),
            Self::Palette => f.write_str("expected a 768-byte Quake RGB palette"),
            Self::Budget(what) => write!(f, "BSP29 {what} exceeds the renderer's load budget"),
        }
    }
}

impl Error for SceneError {}

pub(crate) struct Texture {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) mips: Vec<Vec<u8>>,
}

pub(crate) struct Surface {
    pub(crate) face: usize,
    pub(crate) indices: Range<u32>,
    pub(crate) material: usize,
    pub(crate) page: usize,
    pub(crate) center: [f32; 3],
    pub(crate) radius: f32,
    pub(crate) translating: bool,
}

#[derive(Clone, Copy)]
struct Plane {
    normal: [f32; 3],
    distance: f32,
}

struct Leaf {
    offset: i32,
    marks: Range<usize>,
}

struct Node {
    plane: usize,
    children: [i32; 2],
}

pub struct Scene {
    pub(crate) vertices: Vec<[f32; 7]>,
    pub(crate) indices: Vec<u32>,
    pub(crate) surfaces: Vec<Surface>,
    pub(crate) textures: Vec<Texture>,
    pub(crate) light_pages: Vec<Vec<u8>>,
    planes: Vec<Plane>,
    nodes: Vec<Node>,
    leaves: Vec<Leaf>,
    marks: Vec<usize>,
    visibility: Vec<u8>,
    root: i32,
    vis_leaves: usize,
    face_count: usize,
}

fn i32_at(data: &[u8], at: usize) -> i32 {
    i32::from_le_bytes(data[at..at + 4].try_into().expect("4-byte record field"))
}

fn u16_at(data: &[u8], at: usize) -> usize {
    u16::from_le_bytes(data[at..at + 2].try_into().expect("2-byte record field")).into()
}

fn f32_at(data: &[u8], at: usize) -> f32 {
    f32::from_bits(i32_at(data, at) as u32)
}

fn vec3(data: &[u8], at: usize) -> [f32; 3] {
    [f32_at(data, at), f32_at(data, at + 4), f32_at(data, at + 8)]
}

fn evo([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, z, -y]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn lump(bytes: &[u8], index: usize, stride: usize) -> Result<&[u8], SceneError> {
    let entry = 4 + 8 * index;
    let error = SceneError::Lump(index);
    let offset = usize::try_from(i32_at(bytes, entry)).map_err(|_| error)?;
    let length = usize::try_from(i32_at(bytes, entry + 4)).map_err(|_| error)?;
    if (length != 0 && offset < 124) || length % stride != 0 {
        return Err(error);
    }
    bytes.get(offset..offset.checked_add(length).ok_or(error)?).ok_or(error)
}

impl Scene {
    /// Only world-model faces are prepared. The simulation admits or rejects
    /// maps with inline models separately.
    pub fn from_bsp29(bytes: &[u8], palette: Option<&[u8]>) -> Result<Self, SceneError> {
        if bytes.len() < 124 || i32_at(bytes, 0) != 29 {
            return Err(SceneError::Header);
        }
        let palette = palette
            .map(|rgb| <&[u8; 768]>::try_from(rgb).map_err(|_| SceneError::Palette))
            .transpose()?;
        let models = lump(bytes, 14, 64)?;
        let world = models.get(..64).ok_or(SceneError::Reference("world model"))?;
        let faces = lump(bytes, 7, 20)?;
        let face_start = usize::try_from(i32_at(world, 56)).map_err(|_| SceneError::Reference("world faces"))?;
        let count = usize::try_from(i32_at(world, 60)).map_err(|_| SceneError::Reference("world faces"))?;
        if count == 0 {
            return Err(SceneError::EmptyWorld);
        }
        if count > MAX_VERTICES / 3 {
            return Err(SceneError::Budget("face count"));
        }
        let face_end = face_start.checked_add(count)
            .filter(|&end| end <= faces.len() / 20)
            .ok_or(SceneError::Reference("world faces"))?;
        let source_vertices = lump(bytes, 3, 12)?;
        let edges = lump(bytes, 12, 4)?;
        let surfedges = lump(bytes, 13, 4)?;
        let texinfo = lump(bytes, 6, 40)?;
        let lighting = lump(bytes, 8, 1)?;
        let textures = load_textures(lump(bytes, 2, 1)?, palette)?;
        let mut atlas = LightAtlas::new();
        let mut vertices = Vec::new();
        let mut pending = Vec::with_capacity(count);

        for face_id in face_start..face_end {
            let face = &faces[face_id * 20..][..20];
            let first_edge = usize::try_from(i32_at(face, 4)).map_err(|_| SceneError::Reference("surfedge"))?;
            let edge_count = u16_at(face, 8);
            if edge_count < 3 || first_edge.checked_add(edge_count).is_none_or(|end| end > surfedges.len() / 4) {
                return Err(SceneError::Reference("face surfedges"));
            }
            if vertices.len() + edge_count > MAX_VERTICES {
                return Err(SceneError::Budget("vertex count"));
            }
            let texture_info = texinfo.get(u16_at(face, 10) * 40..)
                .and_then(|data| data.get(..40)).ok_or(SceneError::Reference("texinfo"))?;
            let texture_index = i32_at(texture_info, 32);
            let material = usize::try_from(texture_index).ok()
                .and_then(|index| index.checked_add(1))
                .filter(|&index| index < textures.len()).unwrap_or(0);
            let texture = &textures[material];
            let axes = [vec3(texture_info, 0), vec3(texture_info, 16)];
            let offsets = [f32_at(texture_info, 12), f32_at(texture_info, 28)];
            let mut uv_min = [f32::INFINITY; 2];
            let mut uv_max = [f32::NEG_INFINITY; 2];
            let (mut lo, mut hi) = ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]);
            let base = vertices.len() as u32;

            for index in first_edge..first_edge + edge_count {
                let signed = i32_at(surfedges, index * 4);
                let edge_index = signed.unsigned_abs() as usize;
                if edge_index >= edges.len() / 4 {
                    return Err(SceneError::Reference("edge"));
                }
                let vertex_id = u16_at(edges, edge_index * 4 + if signed < 0 { 2 } else { 0 });
                if vertex_id >= source_vertices.len() / 12 {
                    return Err(SceneError::Reference("vertex"));
                }
                let quake = vec3(source_vertices, vertex_id * 12);
                let xyz = evo(quake);
                let uv = [dot(quake, axes[0]) + offsets[0], dot(quake, axes[1]) + offsets[1]];
                if !xyz.into_iter().chain(uv).all(|value| value.is_finite() && value.abs() <= 16_777_216.0) {
                    return Err(SceneError::Geometry);
                }
                for k in 0..3 {
                    lo[k] = lo[k].min(xyz[k]);
                    hi[k] = hi[k].max(xyz[k]);
                }
                for k in 0..2 {
                    uv_min[k] = uv_min[k].min(uv[k]);
                    uv_max[k] = uv_max[k].max(uv[k]);
                }
                vertices.push([xyz[0], xyz[1], xyz[2], uv[0] / texture.width as f32,
                    uv[1] / texture.height as f32, uv[0], uv[1]]);
            }

            let light_offset = i32_at(face, 16);
            let block_min = uv_min.map(|value| (value / 16.0).floor());
            let block_max = uv_max.map(|value| (value / 16.0).ceil());
            let width = (block_max[0] - block_min[0]) as usize + 1;
            let height = (block_max[1] - block_min[1]) as usize + 1;
            let light = if light_offset >= 0 && face[12] != 255 && i32_at(texture_info, 36) & 1 == 0 {
                if width > LIGHT_PAGE - 2 || height > LIGHT_PAGE - 2 {
                    return Err(SceneError::Budget("lightmap extent"));
                }
                let start = light_offset as usize;
                let samples = lighting.get(start..start + width * height).ok_or(SceneError::Reference("lightmap samples"))?;
                Some(atlas.add(width, height, samples)?)
            } else {
                None
            };
            for vertex in &mut vertices[base as usize..] {
                let uv = match light {
                    Some((_, x, y)) => [
                        x as f32 + 0.5 + vertex[5] / 16.0 - block_min[0],
                        y as f32 + 0.5 + vertex[6] / 16.0 - block_min[1],
                    ],
                    None => [0.5, 0.5],
                };
                vertex[5] = uv[0] / LIGHT_PAGE as f32;
                vertex[6] = uv[1] / LIGHT_PAGE as f32;
            }
            let center = std::array::from_fn(|k| (lo[k] + hi[k]) * 0.5);
            let extent: [f32; 3] = std::array::from_fn(|k| hi[k] - center[k]);
            let surface = Surface {
                face: face_id, indices: 0..0, material, page: light.map_or(0, |p| p.0),
                center, radius: dot(extent, extent).sqrt(), translating: false,
            };
            pending.push((surface, base, edge_count as u32));
        }

        pending.sort_unstable_by_key(|(face, _, _)| (face.material, face.page, face.face));
        let mut indices = Vec::new();
        let mut surfaces = Vec::with_capacity(pending.len());
        for (mut surface, base, count) in pending {
            let start = indices.len() as u32;
            for offset in 1..count - 1 {
                indices.extend_from_slice(&[base, base + offset, base + offset + 1]);
            }
            surface.indices = start..indices.len() as u32;
            surfaces.push(surface);
        }

        let planes = lump(bytes, 1, 20)?.chunks_exact(20).map(|p| Plane {
            normal: evo(vec3(p, 0)), distance: f32_at(p, 12),
        }).collect::<Vec<_>>();
        let nodes = lump(bytes, 5, 24)?.chunks_exact(24).map(|node| Node {
            plane: i32_at(node, 0) as usize,
            children: [u16_at(node, 4) as i16 as i32, u16_at(node, 6) as i16 as i32],
        }).collect::<Vec<_>>();
        let marks = lump(bytes, 11, 2)?.chunks_exact(2).map(|m| u16_at(m, 0)).collect::<Vec<_>>();
        let leaves = lump(bytes, 10, 28)?.chunks_exact(28).map(|leaf| {
            let start = u16_at(leaf, 20);
            Leaf { offset: i32_at(leaf, 4), marks: start..start + u16_at(leaf, 22) }
        }).collect::<Vec<_>>();
        let vis_leaves = usize::try_from(i32_at(world, 52)).map_err(|_| SceneError::Reference("visibility leaves"))?;
        let valid_child = |child: i32| {
            if child < 0 { ((!child) as usize) < leaves.len() } else { (child as usize) < nodes.len() }
        };
        let root = i32_at(world, 36);
        if !valid_child(root) || vis_leaves >= leaves.len()
            || nodes.iter().any(|node| node.plane >= planes.len() || node.children.iter().any(|&c| !valid_child(c)))
            || leaves.iter().any(|leaf| leaf.marks.end > marks.len())
            || marks.iter().any(|&face| face >= faces.len() / 20)
        {
            return Err(SceneError::Reference("visibility tree"));
        }
        Ok(Self {
            vertices, indices, surfaces, textures, light_pages: atlas.pages,
            planes, nodes, leaves, marks, visibility: lump(bytes, 4, 1)?.to_vec(),
            root, vis_leaves, face_count: faces.len() / 20,
        })
    }

    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
    }

    /// Select world-model faces that share a scripted X translation and
    /// verify their combined X bounds match the collision brush.
    pub fn mark_translating_faces(&mut self, faces: Range<usize>, bounds: [f32; 2]) -> Result<(), SceneError> {
        if faces.is_empty()
            || self.surfaces.iter().filter(|surface| faces.contains(&surface.face)).count() != faces.len()
        {
            return Err(SceneError::Reference("translating brush faces"));
        }
        let mut actual = [f32::INFINITY, f32::NEG_INFINITY];
        for surface in self.surfaces.iter().filter(|surface| faces.contains(&surface.face)) {
            for &index in &self.indices[surface.indices.start as usize..surface.indices.end as usize] {
                let x = self.vertices[index as usize][0];
                actual[0] = actual[0].min(x);
                actual[1] = actual[1].max(x);
            }
        }
        if actual != bounds {
            return Err(SceneError::Reference("translating brush X bounds"));
        }
        for surface in &mut self.surfaces {
            surface.translating = faces.contains(&surface.face);
        }
        Ok(())
    }

    pub(crate) fn leaf_at(&self, position: [f32; 3]) -> Option<usize> {
        let mut child = self.root;
        for _ in 0..=self.nodes.len() {
            if child < 0 {
                return Some((!child) as usize);
            }
            let node = &self.nodes[child as usize];
            let plane = self.planes[node.plane];
            let separation = dot(plane.normal, position) - plane.distance;
            if !separation.is_finite() || separation.abs() <= 0.0001 {
                return None;
            }
            child = node.children[(separation < 0.0) as usize];
        }
        None
    }

    pub(crate) fn face_count(&self) -> usize {
        self.face_count
    }

    pub(crate) fn mark_visible(&self, leaf: Option<usize>, mask: &mut [bool]) {
        let vis = leaf.filter(|&index| index > 0 && index <= self.vis_leaves)
            .and_then(|index| usize::try_from(self.leaves[index].offset).ok())
            .and_then(|offset| self.visibility.get(offset..))
            .and_then(|data| decode_vis(data, self.vis_leaves.div_ceil(8)));
        let Some(row) = vis else {
            mask.fill(true);
            return;
        };
        mask.fill(false);
        for (index, leaf) in self.leaves[1..=self.vis_leaves].iter().enumerate() {
            if row[index / 8] & (1 << (index % 8)) != 0 {
                for &face in &self.marks[leaf.marks.clone()] {
                    mask[face] = true;
                }
            }
        }
        if let Some(index) = leaf {
            // The eye's own leaf must remain visible, including custom VIS rows.
            for &face in &self.marks[self.leaves[index].marks.clone()] {
                mask[face] = true;
            }
        }
    }
}

fn decode_vis(data: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut row = Vec::with_capacity(size);
    let mut input = data.iter().copied();
    while row.len() < size {
        let byte = input.next()?;
        if byte == 0 {
            let count = input.next()? as usize;
            if count == 0 || row.len() + count > size {
                return None;
            }
            row.resize(row.len() + count, 0);
        } else {
            row.push(byte);
        }
    }
    Some(row)
}

fn load_textures(data: &[u8], palette: Option<&[u8; 768]>) -> Result<Vec<Texture>, SceneError> {
    let mut textures = vec![Texture { width: 1, height: 1, mips: vec![vec![180]] }];
    if data.is_empty() {
        return Ok(textures);
    }
    if data.len() < 4 {
        return Err(SceneError::Lump(2));
    }
    let count = usize::try_from(i32_at(data, 0)).map_err(|_| SceneError::Lump(2))?;
    if count > 4096 || count > (data.len() - 4) / 4 {
        return Err(SceneError::Budget("texture count"));
    }
    let luma = |index: u8| {
        palette.map_or(index, |p| {
            let i = usize::from(index) * 3;
            ((77 * u32::from(p[i]) + 150 * u32::from(p[i + 1]) + 29 * u32::from(p[i + 2]) + 128) >> 8) as u8
        })
    };
    let mut bytes = 0;
    for index in 0..count {
        let offset = i32_at(data, 4 + index * 4);
        if offset == -1 {
            textures.push(Texture { width: 1, height: 1, mips: vec![vec![180]] });
            continue;
        }
        let offset = usize::try_from(offset).map_err(|_| SceneError::Reference("texture directory"))?;
        let header = data.get(offset..).and_then(|record| record.get(..40))
            .ok_or(SceneError::Reference("texture header"))?;
        let width = i32_at(header, 16) as u32;
        let height = i32_at(header, 20) as u32;
        if !(1..=2048).contains(&width) || !(1..=2048).contains(&height) {
            return Err(SceneError::Budget("texture dimensions"));
        }
        let mut mips = Vec::new();
        for level in 0..4 {
            let relative = i32_at(header, 24 + level * 4);
            if relative == 0 || (width >> level).min(height >> level) == 0 {
                break;
            }
            let offset = usize::try_from(relative).ok().and_then(|rel| offset.checked_add(rel))
                .ok_or(SceneError::Reference("texture mip"))?;
            let length = ((width >> level) * (height >> level)) as usize;
            bytes += length;
            if bytes > MAX_TEXTURE_BYTES {
                return Err(SceneError::Budget("mip data"));
            }
            let pixels = data.get(offset..offset + length).ok_or(SceneError::Reference("texture mip"))?;
            mips.push(pixels.iter().copied().map(luma).collect());
        }
        if mips.is_empty() {
            bytes += (width * height) as usize;
            if bytes > MAX_TEXTURE_BYTES {
                return Err(SceneError::Budget("missing texture"));
            }
            mips.push(vec![180; (width * height) as usize]);
        }
        textures.push(Texture { width, height, mips });
    }
    Ok(textures)
}

struct LightAtlas {
    pages: Vec<Vec<u8>>,
    x: usize,
    y: usize,
    row: usize,
}

impl LightAtlas {
    fn new() -> Self {
        Self { pages: vec![vec![255; LIGHT_PAGE * LIGHT_PAGE]], x: 1, y: 0, row: 1 }
    }

    fn add(&mut self, width: usize, height: usize, data: &[u8]) -> Result<(usize, usize, usize), SceneError> {
        if self.x + width + 2 > LIGHT_PAGE {
            self.x = 0;
            self.y += self.row;
            self.row = 0;
        }
        if self.y + height + 2 > LIGHT_PAGE {
            if self.pages.len() == MAX_LIGHT_PAGES {
                return Err(SceneError::Budget("lightmap pages"));
            }
            self.pages.push(vec![255; LIGHT_PAGE * LIGHT_PAGE]);
            (self.x, self.y, self.row) = (0, 0, 0);
        }
        let page = self.pages.len() - 1;
        for y in 0..height + 2 {
            let from = y.saturating_sub(1).min(height - 1) * width;
            let to = (self.y + y) * LIGHT_PAGE + self.x;
            for x in 0..width + 2 {
                self.pages[page][to + x] = data[from + x.saturating_sub(1).min(width - 1)];
            }
        }
        let result = (page, self.x + 1, self.y + 1);
        self.x += width + 2;
        self.row = self.row.max(height + 2);
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vis_decoder_rejects_truncated_and_oversized_runs() {
        assert_eq!(decode_vis(&[0x02, 0, 2, 0x80], 4), Some(vec![2, 0, 0, 128]));
        for row in [&[0][..], &[0, 0], &[0, 5]] {
            assert_eq!(decode_vis(row, 4), None);
        }
    }
}
