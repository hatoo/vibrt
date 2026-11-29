//! Analytic and mesh light records, IES profiles, and light sampling trees.
use super::upload::UploadArena;
use crate::{gpu_types::*, scene_format, scene_loader::LoadedScene};
use anyhow::{Context, Result};
use optix::SbtRecord;
use std::mem;

/// Device addresses backed by the scene-owned UploadArena.
pub(super) struct UploadedLights {
    pub point_lights: optix_sys::CUdeviceptr,
    pub sun_lights: optix_sys::CUdeviceptr,
    pub spot_lights: optix_sys::CUdeviceptr,
    pub rect_lights: optix_sys::CUdeviceptr,
    pub rect_light_tree: optix_sys::CUdeviceptr,
    pub rect_light_leaves: optix_sys::CUdeviceptr,
    pub mesh_light_tree: optix_sys::CUdeviceptr,
    pub mesh_light_leaves: optix_sys::CUdeviceptr,
    pub mesh_lights: optix_sys::CUdeviceptr,
    pub mesh_light_total_power: f32,
}

pub(super) fn upload(
    scene: &LoadedScene,
    mat_device_ptrs: &[optix_sys::CUdeviceptr],
    tex_slots: &[TextureBinding],
    uploads: &UploadArena,
    d_hg: optix_sys::CUdeviceptr,
    hg_stride: usize,
) -> Result<UploadedLights> {
    // --- Lights ---
    // Patch IES and material pointers before uploading light records.
    let mut point_lights = scene.point_lights.clone();
    let mut spot_lights = scene.spot_lights.clone();
    for shader in point_lights
        .iter_mut()
        .map(|l| &mut l.shader)
        .chain(spot_lights.iter_mut().map(|l| &mut l.shader))
    {
        if *shader != 0 {
            *shader = *mat_device_ptrs
                .get((*shader - 1) as usize)
                .context("light shader material index out of range")?;
        }
    }
    let mut rect_lights = scene.rect_lights.clone();
    for light in &mut rect_lights {
        if light.shader != 0 {
            light.shader = *mat_device_ptrs
                .get((light.shader - 1) as usize)
                .context("area-light shader material index out of range")?;
        }
    }
    let _d_ies_point = upload_ies_buffers(uploads, &mut point_lights, &scene.point_ies)?;
    let _d_ies_spot = upload_ies_buffers(uploads, &mut spot_lights, &scene.spot_ies)?;
    let _d_ies_rect = upload_ies_buffers(uploads, &mut rect_lights, &scene.rect_ies)?;
    let d_points = uploads.copy_slice(&point_lights)?;
    let d_suns = uploads.copy_slice(&scene.sun_lights)?;
    let d_spots = uploads.copy_slice(&spot_lights)?;
    let d_rects = uploads.copy_slice(&rect_lights)?;
    use vibrt_nodes::light_tree::{build, Node};
    let rect_nodes: Vec<_> = rect_lights
        .iter()
        .map(|l| {
            let mut lower = l.corner;
            let mut upper = l.corner;
            for u in [0.0, l.size_u] {
                for v in [0.0, l.size_v] {
                    for c in 0..3 {
                        let p = l.corner[c] + l.u_axis[c] * u + l.v_axis[c] * v;
                        lower[c] = lower[c].min(p);
                        upper[c] = upper[c].max(p);
                    }
                }
            }
            let energy = (0.2126 * l.emission[0] + 0.7152 * l.emission[1] + 0.0722 * l.emission[2])
                * l.size_u
                * l.size_v
                * if l.disk != 0 {
                    std::f32::consts::FRAC_PI_4
                } else {
                    1.0
                };
            Node::emitter(lower, upper, energy, l.normal, l.two_sided != 0)
        })
        .collect();
    let rect_tree = build(&rect_nodes);
    let mesh_nodes: Vec<_> = scene
        .mesh_lights
        .iter()
        .map(|l| {
            let mut lower = [f32::INFINITY; 3];
            let mut upper = [f32::NEG_INFINITY; 3];
            for triangle in &l.triangles {
                for p in [triangle.v0, triangle.v1, triangle.v2] {
                    for c in 0..3 {
                        lower[c] = lower[c].min(p[c]);
                        upper[c] = upper[c].max(p[c]);
                    }
                }
            }
            if l.triangles.is_empty() {
                lower = [0.0; 3];
                upper = [0.0; 3];
            }
            // Mesh normals may span the sphere; use a conservative cone.
            Node::emitter(lower, upper, l.power, [0.0, 0.0, 1.0], true)
        })
        .collect();
    let mesh_tree = build(&mesh_nodes);
    let d_rect_tree = uploads.copy_slice(&rect_tree.nodes)?;
    let d_rect_leaves = uploads.copy_slice(&rect_tree.leaves)?;
    let d_mesh_tree = uploads.copy_slice(&mesh_tree.nodes)?;
    let d_mesh_leaves = uploads.copy_slice(&mesh_tree.leaves)?;

    // Mesh lights: convert each host triangle into the GPU `MeshLightTri`
    // POD, resolving `emission_tex_idx` to the device-side texture
    // pointer/dimensions from `tex_slots`. Then upload per-triangle
    // table and inner CDF. Group selection uses the spatial tree above.
    let mut mesh_lights_gpu: Vec<MeshLight> = Vec::with_capacity(scene.mesh_lights.len());
    let mesh_light_total_power: f32 = scene.mesh_lights.iter().map(|l| l.power.max(0.0)).sum();
    for ml in &scene.mesh_lights {
        let gpu_tris: Vec<MeshLightTri> = ml
            .triangles
            .iter()
            .map(|t| {
                let (tex_ptr, tex_w, tex_h, tex_c) = match t.emission_tex_idx {
                    Some(idx) => tex_slots.get(idx as usize).copied().unwrap_or_default(),
                    None => (0, 0, 0, 0),
                };
                MeshLightTri {
                    geometry: d_hg
                        + (ml.object_idx as usize * 3 * hg_stride
                            + mem::offset_of!(SbtRecord<HitGroupData>, data))
                            as u64,
                    primitive: t.primitive,
                    _pad_geometry: 0,
                    v0: t.v0,
                    _pad0: 0.0,
                    v1: t.v1,
                    _pad1: 0.0,
                    v2: t.v2,
                    area: t.area,
                    emission: t.emission,
                    _pad2: 0.0,
                    uv0: t.uv0,
                    uv1: t.uv1,
                    uv2: t.uv2,
                    _pad3: [0.0, 0.0],
                    emission_tex: tex_ptr,
                    emission_tex_w: tex_w,
                    emission_tex_h: tex_h,
                    emission_tex_channels: tex_c,
                    _pad4: [0, 0, 0],
                }
            })
            .collect();
        let d_tris = uploads.copy_slice(&gpu_tris)?;
        let d_cdf = uploads.copy_slice(&ml.cdf)?;
        mesh_lights_gpu.push(MeshLight {
            triangles: d_tris,
            cdf: d_cdf,
            num_triangles: ml.triangles.len() as u32,
            two_sided: if ml.two_sided { 1 } else { 0 },
            power: ml.power,
            _pad: 0,
        });
    }
    let d_mesh_lights = if mesh_lights_gpu.is_empty() {
        0
    } else {
        uploads.copy_slice(&mesh_lights_gpu)?
    };

    Ok(UploadedLights {
        point_lights: d_points,
        sun_lights: d_suns,
        spot_lights: d_spots,
        rect_lights: d_rects,
        rect_light_tree: d_rect_tree,
        rect_light_leaves: d_rect_leaves,
        mesh_light_tree: d_mesh_tree,
        mesh_light_leaves: d_mesh_leaves,
        mesh_lights: d_mesh_lights,
        mesh_light_total_power,
    })
}

/// Light types that carry an optional IES profile. The trait gives
/// `upload_ies_buffers` a uniform way to patch each light's
/// `ies_data` / `ies_n_v` / `ies_n_h` fields without three near-
/// identical helpers.
trait HasIes {
    fn set_ies(&mut self, data: optix_sys::CUdeviceptr, n_v: u32, n_h: u32);
}
impl HasIes for crate::gpu_types::PointLight {
    fn set_ies(&mut self, data: optix_sys::CUdeviceptr, n_v: u32, n_h: u32) {
        self.ies_data = data;
        self.ies_n_v = n_v;
        self.ies_n_h = n_h;
    }
}
impl HasIes for crate::gpu_types::SpotLight {
    fn set_ies(&mut self, data: optix_sys::CUdeviceptr, n_v: u32, n_h: u32) {
        self.ies_data = data;
        self.ies_n_v = n_v;
        self.ies_n_h = n_h;
    }
}
impl HasIes for crate::gpu_types::AreaRectLight {
    fn set_ies(&mut self, data: optix_sys::CUdeviceptr, n_v: u32, n_h: u32) {
        self.ies_data = data;
        self.ies_n_v = n_v;
        self.ies_n_h = n_h;
    }
}

/// Expand/pack profiles in the Cycles format and patch each light pointer.
/// UploadArena retains the buffers for the lifetime of the scene.
fn upload_ies_buffers<L: HasIes>(
    uploads: &UploadArena,
    lights: &mut [L],
    profiles: &[Option<scene_format::IesProfile>],
) -> Result<Vec<optix_sys::CUdeviceptr>> {
    let mut out = Vec::new();
    for (i, profile) in profiles.iter().enumerate() {
        let Some(p) = profile else {
            continue;
        };
        let buf = vibrt_nodes::ies::pack(
            &p.thetas_deg,
            &p.phis_deg,
            &p.candelas,
            p.peak_candela,
            p.cycles_processed,
        )?;
        let n_h = buf[1].to_bits();
        let n_v = buf[2].to_bits();
        let d = uploads.copy_slice(&buf)?;
        lights[i].set_ies(d, n_v, n_h);
        out.push(d);
    }
    Ok(out)
}
