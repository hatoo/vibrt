//! Material and volume uploads into the scene-owned arena and graph storage.
use super::upload::UploadArena;
use crate::{gpu_types::*, principled, scene_format, scene_loader::LoadedScene};
use anyhow::Result;
use cudarc::driver::CudaStream;
use std::sync::Arc;

pub(super) struct UploadedMaterials {
    pub pointers: Vec<optix_sys::CUdeviceptr>,
    pub world_volume: optix_sys::CUdeviceptr,
}

/// The caller retains both storage owners for as long as these pointers are used.
pub(super) fn upload(
    scene: &LoadedScene,
    tex_slots: &[TextureBinding],
    stream: &Arc<CudaStream>,
    graph_storage: &mut principled::GraphStorage,
    uploads: &UploadArena,
) -> Result<UploadedMaterials> {
    // --- Upload materials ---
    // Colour-graph buffers (node records + per-node LUT data) live for the
    // lifetime of the render; stash them so their CudaSlice drops are
    // deferred. Separate u32 / f32 vectors because RGBCurve LUTs are float.
    // Volume parameter blocks live alongside materials. Each material that
    // has a Volume slot gets one allocation; the device-side `PrincipledGpu`
    // holds a pointer back to it (or null when absent).
    let mut mat_device_ptrs: Vec<optix_sys::CUdeviceptr> = Vec::new();
    // Recursively upload one material node (and its left/right binary-tree
    // children, when present) to the device, returning the device pointer
    // to its PrincipledGpu. Each call may allocate its own color graph
    // buffer + volume buffer + child sub-trees. The depth cap is a sanity
    // guard against producer bugs — even a fully balanced 4-leaf tree only
    // recurses 3 levels deep, so >8 is well past any artist intent.
    fn upload_one_mat(
        mat: &scene_format::PrincipledMaterial,
        tex_slots: &[TextureBinding],
        stream: &Arc<CudaStream>,
        graph_storage: &mut principled::GraphStorage,
        uploads: &UploadArena,
        depth: u32,
    ) -> Result<optix_sys::CUdeviceptr> {
        if depth > 8 {
            anyhow::bail!(
                "PrincipledMaterial Mix tree deeper than 8 levels — likely a \
             producer-side bug; refusing to recurse further"
            );
        }
        let graph = match &mat.color_graph {
            Some(g) => principled::upload_color_graph(
                g,
                tex_slots,
                stream,
                &mut graph_storage.nodes,
                &mut graph_storage.tables,
            )?,
            None => principled::ColorGraphGpu::default(),
        };
        let volume_ptr = match &mat.volume {
            Some(v) => {
                let mut vg = principled::make_volume_gpu(v);
                if let Some(graph) = &v.emission_graph {
                    let binding =
                        principled::upload_shader_graph(graph, tex_slots, stream, graph_storage)?;
                    vg.emission_nodes = binding.nodes;
                    vg.emission_len = binding.len;
                    vg.emission_contexts = binding.contexts;
                }
                uploads.copy(&vg)?
            }
            None => 0,
        };
        let secondary_ptr = match &mat.secondary {
            Some(sec) => upload_one_mat(sec, tex_slots, stream, graph_storage, uploads, depth + 1)?,
            None => 0,
        };
        let left_subtree_ptr = match &mat.left_subtree {
            Some(lhs) => upload_one_mat(lhs, tex_slots, stream, graph_storage, uploads, depth + 1)?,
            None => 0,
        };
        let mut gpu = principled::make_material_data(
            mat,
            tex_slots,
            graph,
            volume_ptr,
            secondary_ptr,
            left_subtree_ptr,
        );
        if let Some(graph) = &mat.shader_graph {
            let binding = principled::upload_shader_graph(graph, tex_slots, stream, graph_storage)?;
            gpu.shader_nodes = binding.nodes;
            gpu.shader_len = binding.len;
            gpu.shader_outputs = binding.outputs;
            gpu.shader_contexts = binding.contexts;
        }
        let mut aov_shaders = Vec::new();
        for aov in &mat.aov_graphs {
            let binding =
                principled::upload_shader_graph(&aov.graph, tex_slots, stream, graph_storage)?;
            let mut aov_gpu = gpu;
            aov_gpu.shader_nodes = binding.nodes;
            aov_gpu.shader_len = binding.len;
            aov_gpu.shader_outputs = binding.outputs;
            aov_gpu.shader_contexts = binding.contexts;
            aov_shaders.push(AovShader {
                material: uploads.copy(&aov_gpu)?,
                index: aov.index,
                _pad: 0,
            });
        }
        if !aov_shaders.is_empty() {
            gpu.aov_shaders = uploads.copy_slice(&aov_shaders)?;
            gpu.num_aov_shaders = aov_shaders.len() as u32;
        }
        let (contexts, bump) = principled::surface_requirements(mat)?;
        gpu.surface_contexts = contexts;
        gpu.surface_bump = i32::from(bump);
        uploads.copy(&gpu)
    }
    for mat in &scene.file.materials {
        let p = upload_one_mat(mat, tex_slots, stream, graph_storage, uploads, 0)?;
        mat_device_ptrs.push(p);
    }
    // World volume sits in LaunchParams and is shared by every ray that
    // doesn't enter a tighter mesh-bounded volume. Allocated once.
    let world_volume_ptr: optix_sys::CUdeviceptr = match &scene.file.world_volume {
        Some(v) => {
            let mut vg = principled::make_volume_gpu(v);
            if let Some(graph) = &v.emission_graph {
                let binding =
                    principled::upload_shader_graph(graph, tex_slots, stream, graph_storage)?;
                vg.emission_nodes = binding.nodes;
                vg.emission_len = binding.len;
                vg.emission_contexts = binding.contexts;
            }
            uploads.copy(&vg)?
        }
        None => 0,
    };

    Ok(UploadedMaterials {
        pointers: mat_device_ptrs,
        world_volume: world_volume_ptr,
    })
}
