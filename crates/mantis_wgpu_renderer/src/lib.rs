//! Headless BSP rasterization on a caller-owned wgpu device and queue.

mod bsp;

pub use bsp::{Scene, SceneError};
use bsp::LIGHT_PAGE;
use mantis_cpu_renderer::{Camera, Vec3};
use std::{collections::BTreeMap, io, ops::Range};
use wgpu::util::DeviceExt;

pub const LUMA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24Plus;
const NEAR: f32 = 0.125;

#[derive(Clone, Copy, Debug, Default)]
pub enum Shading {
    #[default]
    BakedLight,
    Calibration,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DrawStats {
    pub draws: usize,
    pub triangles: u32,
}

pub struct RasterRenderer {
    dimensions: [u32; 2],
    range: f32,
    background: u8,
    shading: Shading,
    pvs: bool,
    scene: Scene,
    last_leaf: Option<Option<usize>>,
    visible: Vec<bool>,
    visible_surfaces: Vec<usize>,
    draws: Vec<((usize, usize), Range<u32>, bool)>,
    pipeline: wgpu::RenderPipeline,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    view_uniform: wgpu::Buffer,
    view_group: wgpu::BindGroup,
    materials: BTreeMap<(usize, usize), wgpu::BindGroup>,
    depth: wgpu::TextureView,
}

impl RasterRenderer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        mut scene: Scene,
        dimensions: [u32; 2],
        range: f32,
        background: u8,
        shading: Shading,
        pvs: bool,
    ) -> io::Result<Self> {
        if dimensions.contains(&0) || !range.is_finite() || range <= NEAR {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid raster sensor settings"));
        }
        let limits = device.limits();
        if dimensions.iter().any(|&side| side > limits.max_texture_dimension_2d)
            || scene.textures.iter().any(|t| t.width.max(t.height) > limits.max_texture_dimension_2d)
            || LIGHT_PAGE as u32 > limits.max_texture_dimension_2d
            || (scene.vertices.len() as u64 * 28).max(scene.indices.len() as u64 * 4) > limits.max_buffer_size
        {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "raster resources exceed wgpu device limits"));
        }

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Mantis BSP29 raster shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("raster.wgsl").into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Mantis BSP29 luma pass"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("project"),
                compilation_options: Default::default(),
                buffers: &[wgpu::VertexBufferLayout {
                    array_stride: 28,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x2, 2 => Float32x2],
                }],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("shade"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: LUMA_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::RED,
                })],
            }),
            multiview: None,
            cache: None,
        });
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BSP29 vertices"),
            contents: &scene.vertices.drain(..).flatten().flat_map(f32::to_le_bytes).collect::<Vec<_>>(),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BSP29 indices"),
            contents: &scene.indices.drain(..).flat_map(u32::to_le_bytes).collect::<Vec<_>>(),
            usage: wgpu::BufferUsages::INDEX,
        });
        scene.vertices = Vec::new();
        scene.indices = Vec::new();
        let view_uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("raster camera"),
            size: 80,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let view_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("raster camera"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: view_uniform.as_entire_binding() }],
        });
        let base_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("repeating BSP mip textures"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let light_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("BSP lightmaps"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let base_views: Vec<_> = scene.textures.drain(..).map(|texture| {
            upload_luma(device, queue, [texture.width, texture.height], &texture.mips)
        }).collect();
        let light_views: Vec<_> = scene.light_pages.drain(..).map(|pixels| {
            upload_luma(device, queue, [LIGHT_PAGE as u32; 2], &[pixels])
        }).collect();
        let layout = pipeline.get_bind_group_layout(1);
        let mut materials = BTreeMap::new();
        for surface in &scene.surfaces {
            materials.entry((surface.material, surface.page)).or_insert_with(|| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("BSP material with lightmap"),
                    layout: &layout,
                    entries: &[
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&base_views[surface.material]) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&base_sampler) },
                        wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&light_views[surface.page]) },
                        wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&light_sampler) },
                    ],
                })
            });
        }
        let depth = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("private BSP occlusion depth"),
            size: extent(dimensions),
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        }).create_view(&Default::default());
        let visible = vec![true; scene.face_count()];
        let visible_surfaces = (0..scene.surfaces.len()).collect();
        Ok(Self {
            dimensions, range, background, shading, pvs, scene, last_leaf: None,
            visible, visible_surfaces, draws: Vec::new(), pipeline, vertices, indices,
            view_uniform, view_group, materials, depth,
        })
    }

    /// Record one view for the caller's submission. Use a single record per
    /// submission because the camera uniform and depth attachment are reused.
    pub fn record(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: Camera,
        target: &wgpu::TextureView,
    ) -> io::Result<DrawStats> {
        self.record_with_brush_x(queue, encoder, camera, target, 0.0)
    }

    /// Draw a committed brush pose using the same offset for culling and projection.
    pub fn record_with_brush_x(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        camera: Camera,
        target: &wgpu::TextureView,
        brush_x: f32,
    ) -> io::Result<DrawStats> {
        let eye = components(camera.eye());
        let forward = components(camera.forward());
        let right = components(camera.right());
        let up = components(camera.up());
        let focal = camera.focal_pixels() as f32;
        if !eye.iter().all(|axis| axis.is_finite()) || !focal.is_finite() || focal <= 0.0 {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid raster camera pose"));
        }
        if !brush_x.is_finite() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "invalid raster brush pose"));
        }
        let [width, height] = self.dimensions;
        let x_scale = 2.0 * focal / width as f32;
        let y_scale = 2.0 * focal / height as f32;
        let [x_tan, y_tan] = [x_scale.recip(), y_scale.recip()];
        let [x_radius, y_radius] = [(1.0 + x_tan * x_tan).sqrt(), (1.0 + y_tan * y_tan).sqrt()];
        let values = [
            eye[0], eye[1], eye[2], self.range, forward[0], forward[1], forward[2], NEAR,
            right[0], right[1], right[2], x_scale, up[0], up[1], up[2], y_scale,
            f32::from(u8::from(matches!(self.shading, Shading::Calibration))), brush_x, 0.0, 0.0,
        ];
        let mut bytes = [0; 80];
        for (field, value) in bytes.chunks_exact_mut(4).zip(values) {
            field.copy_from_slice(&value.to_le_bytes());
        }
        queue.write_buffer(&self.view_uniform, 0, &bytes);
        if self.pvs {
            let leaf = self.scene.leaf_at(eye);
            if self.last_leaf != Some(leaf) {
                self.scene.mark_visible(leaf, &mut self.visible);
                self.visible_surfaces.clear();
                self.visible_surfaces.extend(self.scene.surfaces.iter().enumerate()
                    .filter(|(_, surface)| surface.translating || self.visible[surface.face]).map(|(i, _)| i));
                self.last_leaf = Some(leaf);
            }
        }

        self.draws.clear();
        let mut triangles = 0;
        for &i in &self.visible_surfaces {
            let surface = &self.scene.surfaces[i];
            let shift = if surface.translating { brush_x } else { 0.0 };
            let delta = [surface.center[0] + shift - eye[0], surface.center[1] - eye[1], surface.center[2] - eye[2]];
            let z = dot(delta, forward);
            let r = surface.radius;
            if z + r < NEAR || z - r > self.range
                || dot(delta, right).abs() > z * x_tan + r * x_radius
                || dot(delta, up).abs() > z * y_tan + r * y_radius
            {
                continue;
            }
            triangles += (surface.indices.end - surface.indices.start) / 3;
            let material = (surface.material, surface.page);
            if let Some((previous, range, translating)) = self.draws.last_mut() {
                if *previous == material && *translating == surface.translating
                    && range.end == surface.indices.start
                {
                    range.end = surface.indices.end;
                    continue;
                }
            }
            self.draws.push((material, surface.indices.clone(), surface.translating));
        }

        let background = f64::from(self.background) / 255.0;
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("BSP29 sensor render"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: background, g: 0.0, b: 0.0, a: 1.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Discard }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.view_group, &[]);
        pass.set_vertex_buffer(0, self.vertices.slice(..));
        pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        let mut last = None;
        for (material, indices, translating) in &self.draws {
            if last != Some(*material) {
                pass.set_bind_group(1, &self.materials[material], &[]);
                last = Some(*material);
            }
            // The vertex shader uses the first instance as its translation selector.
            let instance = u32::from(*translating);
            pass.draw_indexed(indices.clone(), 0, instance..instance + 1);
        }
        Ok(DrawStats { draws: self.draws.len(), triangles })
    }
}

pub fn extent([width, height]: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d { width, height, depth_or_array_layers: 1 }
}

fn upload_luma(device: &wgpu::Device, queue: &wgpu::Queue, [width, height]: [u32; 2], levels: &[Vec<u8>]) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("BSP luminance image"),
        size: extent([width, height]),
        mip_level_count: levels.len() as u32,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: LUMA_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (level, data) in levels.iter().enumerate() {
        let [width, height] = [(width >> level).max(1), (height >> level).max(1)];
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &texture, mip_level: level as u32,
                origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width), rows_per_image: Some(height) },
            extent([width, height]),
        );
    }
    texture.create_view(&Default::default())
}

fn components(Vec3(x, y, z): Vec3) -> [f32; 3] {
    [x as f32, y as f32, z as f32]
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
