//! GPU scene ownership. Uploads never borrow Blender or Python buffers.
use super::{light_uploads, material_uploads, mesh_uploads, session::RenderSession, upload::*};
use crate::{
    camera,
    gpu_types::*,
    material::ShaderRequirements,
    principled, scene_format,
    scene_loader::{self, LoadedScene},
    shader_compile::CompiledShaders,
    CudaResultExt, Progress,
};
use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, CudaStream, DevicePtr};
use optix::{
    accel::{self, AccelBuildOptions, BuildInput, TriangleArrayInput},
    *,
};
use std::{
    mem,
    rc::Rc,
    sync::Arc,
    time::{Duration, Instant},
};

/// Owns a complete uploaded scene and borrows only its GPU session.
/// Multiple RenderJobs can use it without retaining source arrays or reuploading.
pub struct GpuScene<'session> {
    session: &'session RenderSession,
    shaders: Rc<CompiledShaders>,
    pub(super) params: LaunchParams,
    sbt: optix_sys::OptixShaderBindingTable,
    camera: scene_format::CameraDesc,
    pub(super) settings: scene_format::RenderSettings,
    aov_names: Vec<String>,
    pub(super) ptx_time: Duration,
    pub(super) pipeline_time: Duration,
    pub(super) upload_time: Duration,
    _uploads: UploadArena,
    _textures: Vec<CudaSlice<f32>>,
    _graphs: principled::GraphStorage,
    _accels: Vec<CudaSlice<u8>>,
    _meshes: mesh_uploads::MeshUploads,
    _material_tables: Vec<CudaSlice<u64>>,
}

impl GpuScene<'_> {
    pub fn upload<'session>(
        session: &'session RenderSession,
        scene: &LoadedScene,
        progress: &mut dyn Progress,
    ) -> Result<GpuScene<'session>> {
        anyhow::ensure!(!progress.cancelled(), "render cancelled");
        let requirements = ShaderRequirements::new(
            &scene.file.materials,
            scene.file.aov_names.len(),
            scene.file.world_volume.as_ref(),
        )?;
        let (shaders, ptx_time, pipeline_time) = session.shaders(requirements, progress)?;
        let raygen_pg = &shaders.raygen;
        let miss_rg_pg = &shaders.miss_radiance;
        let miss_shadow_pg = &shaders.miss_shadow;
        let hit_rg_pg = &shaders.hit_radiance;
        let hit_shadow_pg = &shaders.hit_shadow;
        let stream = session.stream()?;
        let uploads = UploadArena {
            stream: stream.clone(),
            buffers: Default::default(),
        };
        let render_settings = scene.file.render;
        let t_scene_upload = Instant::now();
        // --- Upload textures (shared across materials) ---
        let mut _tex_buffers: Vec<CudaSlice<f32>> = Vec::new();
        let tex_slots = principled::upload_textures(&scene.textures, &stream, &mut _tex_buffers)?;
        let texture_bytes: usize = _tex_buffers.iter().map(|b| b.len() * 4).sum();
        let source_bytes: usize = scene.textures.iter().map(|t| t.data().len() * 4).sum();
        progress.log(&format!(
            "GPU textures: {:.2} MiB (source {:.2} MiB)",
            texture_bytes as f64 / 1_048_576.0,
            source_bytes as f64 / 1_048_576.0,
        ));

        let mut graph_storage = principled::GraphStorage::default();
        let material_uploads::UploadedMaterials {
            pointers: mat_device_ptrs,
            world_volume: world_volume_ptr,
        } = material_uploads::upload(scene, &tex_slots, &stream, &mut graph_storage, &uploads)?;

        // --- Build per-mesh GAS ---
        let build_options = AccelBuildOptions {
            build_flags: BuildFlags::PREFER_FAST_TRACE,
            operation: BuildOperation::Build,
        };

        struct MeshGpu {
            attributes: Vec<crate::gpu_types::ShaderAttribute>,
            handle: optix_sys::OptixTraversableHandle,
            d_verts: optix_sys::CUdeviceptr,
            d_normals: optix_sys::CUdeviceptr,
            d_indices: optix_sys::CUdeviceptr,
            d_uvs: optix_sys::CUdeviceptr,
            d_mat_indices: optix_sys::CUdeviceptr,
            d_vertex_colors: optix_sys::CUdeviceptr,
            d_vertex_alphas: optix_sys::CUdeviceptr,
            d_tangents: optix_sys::CUdeviceptr,
            d_curve_radii: optix_sys::CUdeviceptr,
            num_verts: i32,
        }
        let mut _buffers: Vec<CudaSlice<u8>> = Vec::new();
        let mut scratch = Vec::new();
        let mut mesh_uploads = mesh_uploads::MeshUploads::new(stream.clone())?;
        let mut meshes_gpu: Vec<MeshGpu> = Vec::new();

        for m in &scene.meshes {
            let verts_ptr = mesh_uploads.copy_slice(&m.vertices[..])?;
            let idx_ptr = mesh_uploads.copy_slice(&m.indices[..])?;

            let vert_ptrs = [verts_ptr];
            let flags = [GeometryFlags::NONE];
            let num_verts = (m.vertices.len() / 3) as u32;
            let num_tris = (m.indices.len() / 3) as u32;

            let tri_input = TriangleArrayInput::new(
                &vert_ptrs,
                num_verts,
                VertexFormat::Float3,
                3 * mem::size_of::<f32>() as u32,
                &flags,
            )
            .with_indices(
                idx_ptr,
                num_tris,
                IndicesFormat::UnsignedInt3,
                3 * mem::size_of::<u32>() as u32,
            );

            let d_curve_radii = mesh_uploads.copy_slice(&m.curve_radii[..])?;
            let radius_ptrs = [d_curve_radii];
            let bi = [if d_curve_radii == 0 {
                BuildInput::Triangles(tri_input)
            } else {
                BuildInput::Curves(optix::accel::CurveArrayInput {
                    vertex_buffers: &vert_ptrs,
                    radius_buffers: &radius_ptrs,
                    num_vertices: num_verts,
                    index_buffer: idx_ptr,
                    num_primitives: num_tris,
                    index_stride: 12,
                    flags: GeometryFlags::NONE,
                })
            }];
            // Wait only when GAS construction needs the position/index arrays.
            mesh_uploads.wait_on_consumer()?;
            let built = session
                .build_accel(&build_options, &bi)
                .context("mesh GAS")?;
            let handle = built.handle;
            let d_normals = mesh_uploads.copy_slice(&m.normals[..])?;
            let d_uvs = mesh_uploads.copy_slice(&m.uvs[..])?;
            let d_mat_indices = mesh_uploads.copy_slice(&m.material_indices[..])?;
            let d_vertex_colors = mesh_uploads.copy_slice(&m.vertex_colors[..])?;
            let d_vertex_alphas = mesh_uploads.copy_slice(&m.vertex_alphas[..])?;
            let d_tangents = mesh_uploads.copy_slice(&m.tangents[..])?;

            let mut attributes = Vec::new();
            for (key, values) in &m.attributes {
                let data = mesh_uploads.copy_slice(&values[..])?;
                attributes.push(crate::gpu_types::ShaderAttribute {
                    key: *key,
                    data,
                    count: (values.len() / 4) as u32,
                    _pad: 0,
                });
            }
            meshes_gpu.push(MeshGpu {
                attributes,
                handle,
                d_verts: verts_ptr,
                d_normals,
                d_indices: idx_ptr,
                d_uvs,
                d_mat_indices,
                d_vertex_colors,
                d_vertex_alphas,
                d_tangents,
                d_curve_radii,
                num_verts: num_verts as i32,
            });

            scratch.push(built.scratch);
            _buffers.push(built.output);
        }
        mesh_uploads.finish()?;
        scratch.clear();

        // Reverse mapping object_idx → mesh_light_idx (or -1 when the object
        // isn't registered as a mesh-light). Built before the SBT loop so each
        // HitGroupData can carry the right `area_light_group`. The mesh-light
        // device upload itself happens later (after light gathering) — it
        // only consumes the table; doesn't write to it.
        let object_to_mesh_light: Vec<i32> = {
            let mut m = vec![-1i32; scene.objects.len()];
            for (i, ml) in scene.mesh_lights.iter().enumerate() {
                if let Some(slot) = m.get_mut(ml.object_idx as usize) {
                    *slot = i as i32;
                }
            }
            m
        };

        // --- Per-object SBT records: radiance, shadow and geometry query ---
        let mut tri_hg_records: Vec<SbtRecord<HitGroupData>> = Vec::new();
        let mut gas_entries: Vec<GasEntry> = Vec::new();
        let mut _mat_table_bufs: Vec<CudaSlice<u64>> = Vec::new();
        let mesh_bounds: Vec<_> = scene
            .meshes
            .iter()
            .map(|mesh| compute_mesh_bounds(&mesh.vertices, &mesh.curve_radii))
            .collect();
        for (obj_idx, obj) in scene.objects.iter().enumerate() {
            let m = &meshes_gpu[obj.mesh as usize];
            let mat_ptr = *mat_device_ptrs
                .get(obj.material as usize)
                .ok_or_else(|| anyhow::anyhow!("object {} material index out of range", obj_idx))?;

            // Per-object material table (used when the mesh has per-triangle IDs).
            let obj_materials = &scene.file.objects[obj_idx].materials;
            let (materials_ptr, num_materials) = if !obj_materials.is_empty() {
                let ptrs: Vec<u64> = obj_materials
                    .iter()
                    .map(|mi| match mat_device_ptrs.get(*mi as usize).copied() {
                        Some(p) => p as u64,
                        None => {
                            eprintln!(
                                "[vibrt] warn: object {} per-tri material index {} out of range \
                             (have {} materials) — falling back to object's primary material",
                                obj_idx,
                                mi,
                                mat_device_ptrs.len()
                            );
                            mat_ptr as u64
                        }
                    })
                    .collect();
                let slice = stream.clone_htod(&ptrs).cuda()?;
                let (p, _) = slice.device_ptr(&stream);
                _mat_table_bufs.push(slice);
                (p as optix_sys::CUdeviceptr, ptrs.len() as i32)
            } else {
                (0, 0)
            };

            let mut attributes = m.attributes.clone();
            for (name, value) in &scene.file.objects[obj_idx].attributes {
                let key = vibrt_nodes::shader::attribute_key(name);
                anyhow::ensure!(
                    !attributes.iter().any(|a| a.key == key),
                    "Duplicate object/mesh attribute {name:?}"
                );
                attributes.push(crate::gpu_types::ShaderAttribute {
                    key,
                    data: uploads.copy_slice(value)?,
                    count: 1,
                    _pad: 0,
                });
            }
            let hg = HitGroupData {
                attributes: if attributes.is_empty() {
                    0
                } else {
                    uploads.copy_slice(&attributes)?
                },
                num_attributes: attributes.len() as u32,
                mat: mat_ptr,
                vertices: m.d_verts,
                normals: m.d_normals,
                indices: m.d_indices,
                uvs: m.d_uvs,
                num_vertices: m.num_verts,
                // Mesh-light index for this instance, or -1 when the object
                // isn't registered for mesh-light NEE. The closest-hit shader
                // checks `>= 0` to enable MIS-weighting of BSDF-sampled
                // emission against the NEE sampler.
                area_light_group: object_to_mesh_light.get(obj_idx).copied().unwrap_or(-1),
                material_indices: m.d_mat_indices,
                materials: materials_ptr,
                num_materials,
                vertex_colors: m.d_vertex_colors,
                vertex_alphas: m.d_vertex_alphas,
                tangents: m.d_tangents,
                curve_radii: m.d_curve_radii,
                bounds_min: mesh_bounds[obj.mesh as usize].0,
                bounds_max: mesh_bounds[obj.mesh as usize].1,
                object_to_world: obj.transform,
                world_to_object: crate::transform::invert(&obj.transform),
                object_color: scene.file.objects[obj_idx].object_color,
                object_index: scene.file.objects[obj_idx].object_index,
                instance_id: obj_idx as u32,
                light_pdf: {
                    if let Some(light) = scene
                        .mesh_lights
                        .iter()
                        .find(|l| l.object_idx as usize == obj_idx)
                    {
                        let mut densities =
                            vec![0.0f32; scene.meshes[obj.mesh as usize].indices.len() / 3];
                        for (index, tri) in light.triangles.iter().enumerate() {
                            densities[tri.primitive as usize] =
                                (light.cdf[index + 1] - light.cdf[index]) / tri.area.max(1e-30);
                        }
                        uploads.copy_slice(&densities)?
                    } else {
                        0
                    }
                },
            };
            let (hit_rg_pg, hit_shadow_pg) = if m.d_curve_radii == 0 {
                (hit_rg_pg, hit_shadow_pg)
            } else {
                (&shaders.curve_radiance, &shaders.curve_shadow)
            };
            tri_hg_records.push(SbtRecord::new(hit_rg_pg, hg)?);
            tri_hg_records.push(SbtRecord::new(hit_shadow_pg, hg)?);
            let query_pg = if m.d_curve_radii == 0 {
                &shaders.hit_query
            } else {
                &shaders.curve_query
            };
            tri_hg_records.push(SbtRecord::new(query_pg, hg)?);
            gas_entries.push(GasEntry {
                handle: m.handle,
                sbt_offset: (obj_idx as u32) * 3,
                transform: obj.transform,
                cast_shadow: scene.file.objects[obj_idx].cast_shadow,
                camera_visible: scene.file.objects[obj_idx].camera_visible,
                // An instance can share a GAS with differently shaded instances.
                // Inspect every slot, including the fallback for invalid face IDs.
                opaque: std::iter::once(obj.material)
                    .chain(obj_materials.iter().copied())
                    .all(|id| {
                        let material = scene
                            .file
                            .materials
                            .get(id as usize)
                            .unwrap_or(&scene.file.materials[obj.material as usize]);
                        !principled::needs_any_hit(material)
                    }),
            });
        }

        // --- Build IAS ---
        if gas_entries.is_empty() {
            anyhow::bail!("no geometry in scene");
        }
        // Visibility mask bits (mirrored in `scene_loader::VIS_MASK_*`):
        //   0x01 = primary radiance (camera ray + specular bounce chain)
        //   0x02 = shadow ray (= "blocks NEE shadow rays from receivers"
        //          when AND-masked into the ray's mask)
        //   0x04 = secondary radiance (diffuse bounce continuation)
        // Camera-hidden emissive meshes drop the 0x01 bit so camera/specular
        // rays pass straight through, while still appearing on diffuse-bounce
        // rays + appearing as a NEE source via mesh-lights.
        let instances: Vec<optix_sys::OptixInstance> = gas_entries
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let mut mask: u32 = scene_loader::VIS_MASK_SECONDARY;
                if e.camera_visible {
                    mask |= scene_loader::VIS_MASK_PRIMARY;
                }
                if e.cast_shadow {
                    mask |= scene_loader::VIS_MASK_SHADOW;
                }
                optix_sys::OptixInstance {
                    transform: e.transform,
                    instanceId: i as u32,
                    sbtOffset: e.sbt_offset,
                    visibilityMask: mask,
                    flags: if e.opaque {
                        InstanceFlags::DISABLE_ANYHIT.bits()
                    } else {
                        InstanceFlags::NONE.bits()
                    },
                    traversableHandle: e.handle,
                    pad: [0; 2],
                }
            })
            .collect();
        let d_instances = uploads.copy_slice(&instances)?;
        let ias_input = [BuildInput::Instances(accel::InstanceArrayInput {
            instances: d_instances,
            num_instances: instances.len() as u32,
        })];
        let built = session
            .build_accel(&build_options, &ias_input)
            .context("scene IAS")?;
        let traversable = built.handle;
        stream.synchronize().cuda()?;
        drop(built.scratch);
        _buffers.push(built.output);

        // --- SBT ---
        let raygen_record = SbtRecord::new(raygen_pg, RayGenData {})?;
        let miss_rg_record = SbtRecord::new(miss_rg_pg, MissData { _unused: 0 })?;
        let miss_shadow_record = SbtRecord::new(miss_shadow_pg, MissData { _unused: 0 })?;

        let d_rg = uploads.copy(&raygen_record)?;
        let mut miss_bytes: Vec<u8> = Vec::new();
        let miss_stride = mem::size_of_val(&miss_rg_record);
        miss_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(&miss_rg_record as *const _ as *const u8, miss_stride)
        });
        miss_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(&miss_shadow_record as *const _ as *const u8, miss_stride)
        });
        let miss_query_record = SbtRecord::new(&shaders.miss_query, MissData { _unused: 0 })?;
        miss_bytes.extend_from_slice(unsafe {
            std::slice::from_raw_parts(&miss_query_record as *const _ as *const u8, miss_stride)
        });
        let d_miss = uploads.copy_slice(&miss_bytes)?;

        let hg_stride = mem::size_of::<SbtRecord<HitGroupData>>();
        let mut hg_bytes: Vec<u8> = Vec::new();
        for rec in &tri_hg_records {
            hg_bytes.extend_from_slice(unsafe {
                std::slice::from_raw_parts(rec as *const _ as *const u8, hg_stride)
            });
        }
        let d_hg = uploads.copy_slice(&hg_bytes)?;
        // Retain only SBT geometry pointers for camera containment in bounded media.
        let initial_volumes: Vec<u64> = scene
            .file
            .objects
            .iter()
            .enumerate()
            .filter_map(|(i, object)| {
                std::iter::once(&object.material)
                    .chain(object.materials.iter())
                    .any(|m| {
                        scene
                            .file
                            .materials
                            .get(*m as usize)
                            .is_some_and(|m| m.volume.is_some())
                    })
                    .then_some(
                        d_hg + (i * 3 * hg_stride
                            + std::mem::offset_of!(SbtRecord<HitGroupData>, data))
                            as u64,
                    )
            })
            .collect();
        let initial_volumes_ptr = uploads.copy_slice(&initial_volumes)?;

        let mut sbt_builder = ShaderBindingTableBuilder::new(d_rg)
            .miss_records(d_miss, miss_stride as u32, 3)
            .hitgroup_records(d_hg, hg_stride as u32, tri_hg_records.len() as u32);
        let mut callable_records = vec![SbtRecord::new(
            &shaders.query_callable,
            MissData { _unused: 0 },
        )?];
        if let Some(callable) = &shaders.shader_callable {
            callable_records.push(SbtRecord::new(callable, MissData { _unused: 0 })?);
        }
        for callable in &shaders.material_callables {
            callable_records.push(SbtRecord::new(callable, MissData { _unused: 0 })?);
        }
        sbt_builder = sbt_builder.callables_records(
            uploads.copy_slice(&callable_records)?,
            mem::size_of::<SbtRecord<MissData>>() as u32,
            callable_records.len() as u32,
        );
        let sbt = sbt_builder.build()?;

        let lights = light_uploads::upload(
            scene,
            &mat_device_ptrs,
            &tex_slots,
            &uploads,
            d_hg,
            hg_stride,
        )?;

        // --- World / envmap ---
        let (world_type, world_color, world_strength) = match &scene.file.world {
            Some(scene_format::WorldDesc::Constant { color, strength }) => (0, *color, *strength),
            Some(scene_format::WorldDesc::Envmap { strength, .. }) => (1, [0.0; 3], *strength),
            // For mixed worlds the per-layer strengths live on each
            // EnvmapLayer; world_strength is unused on the kernel side
            // (world_background takes the layer mix).
            Some(scene_format::WorldDesc::Mixed { .. }) => (2, [0.0; 3], 1.0),
            None => (0, [0.0; 3], 0.0),
        };
        let envmap_rot = match &scene.file.world {
            Some(scene_format::WorldDesc::Envmap { rotation_z_rad, .. }) => *rotation_z_rad,
            _ => 0.0,
        };
        let (d_envmap, env_w, env_h, d_mcdf, d_ccdf, env_integral) =
            if let Some((rgb, w, h)) = &scene.envmap_rgb {
                let d_env = uploads.copy_slice(rgb)?;
                let (m, c, total) = super::lighting::build_envmap_cdf(rgb, *w, *h);
                let d_m = uploads.copy_slice(&m)?;
                let d_c = uploads.copy_slice(&c)?;
                (d_env, *w as i32, *h as i32, d_m, d_c, total)
            } else {
                (0, 0, 0, 0, 0, 0.0)
            };
        // Mixed-envmap layers (uploaded only when WorldDesc::Mixed).
        let (d_envmap_a, env_w_a, env_h_a) = if let Some((rgb, w, h)) = &scene.envmap_layer_a_rgb {
            let d = uploads.copy_slice(rgb)?;
            (d, *w as i32, *h as i32)
        } else {
            (0, 0, 0)
        };
        let (d_envmap_b, env_w_b, env_h_b) = if let Some((rgb, w, h)) = &scene.envmap_layer_b_rgb {
            let d = uploads.copy_slice(rgb)?;
            (d, *w as i32, *h as i32)
        } else {
            (0, 0, 0)
        };
        let (env_strength_a, env_strength_b, env_rot_a, env_rot_b, env_mix_fac, env_split_camera) =
            match &scene.file.world {
                Some(scene_format::WorldDesc::Mixed {
                    a,
                    b,
                    fac,
                    split_by_camera_ray,
                }) => (
                    a.strength,
                    b.strength,
                    a.rotation,
                    b.rotation,
                    *fac,
                    if *split_by_camera_ray { 1 } else { 0 },
                ),
                _ => (
                    0.0,
                    0.0,
                    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                    0.0,
                    0,
                ),
            };

        let params = LaunchParams {
            initial_volumes: initial_volumes_ptr,
            num_initial_volumes: initial_volumes.len() as u32,
            aov_data: 0,
            num_aovs: scene.file.aov_names.len() as u32,
            image: 0,
            accumulation: 0,
            adaptive_buffer: 0,
            adaptive_phase: 0,
            adaptive_min_samples: 0,
            adaptive_threshold: 0.0,
            width: render_settings.width,
            height: render_settings.height,
            samples_per_pixel: render_settings.spp,
            sample_start: 0,
            sample_count: 1,
            film_transparent: render_settings.film_transparent as u32,
            has_shadow_transparency: u32::from(
                scene.file.materials.iter().any(principled::needs_any_hit),
            ),
            max_depth: render_settings.max_depth,
            max_diffuse_bounces: render_settings.max_diffuse_bounces,
            max_glossy_bounces: render_settings.max_glossy_bounces,
            max_transmission_bounces: render_settings.max_transmission_bounces,
            max_transparent_bounces: render_settings.max_transparent_bounces,
            cam_eye: [0.0; 3],
            cam_u: [0.0; 3],
            cam_v: [0.0; 3],
            cam_w: [0.0; 3],
            cam_lens_radius: scene.file.camera.lens_radius,
            cam_aperture_blades: if scene.file.camera.aperture_blades >= 3 {
                scene.file.camera.aperture_blades as f32
            } else {
                0.0
            },
            cam_aperture_rotation: scene.file.camera.aperture_rotation,
            cam_inv_aperture_ratio: scene.file.camera.aperture_ratio.max(0.01).recip(),
            cam_filter_table: uploads.copy_slice(&vibrt_nodes::camera::filter_table(
                scene.file.camera.filter_type,
                scene.file.camera.filter_width,
            ))?,
            cam_focal_distance: scene.file.camera.focal_distance,
            cam_clip_start: scene.file.camera.clip_start,
            cam_clip_end: scene.file.camera.clip_end,
            cam_shift_x: scene.file.camera.shift_x,
            cam_shift_y: scene.file.camera.shift_y,
            cam_orthographic: u32::from(scene.file.camera.ortho_height > 0.0),
            traversable,
            num_point_lights: scene.point_lights.len() as i32,
            point_lights: lights.point_lights,
            num_sun_lights: scene.sun_lights.len() as i32,
            sun_lights: lights.sun_lights,
            num_spot_lights: scene.spot_lights.len() as i32,
            spot_lights: lights.spot_lights,
            num_rect_lights: scene.rect_lights.len() as i32,
            rect_lights: lights.rect_lights,
            rect_light_tree: lights.rect_light_tree,
            rect_light_leaves: lights.rect_light_leaves,
            mesh_light_tree: lights.mesh_light_tree,
            mesh_light_leaves: lights.mesh_light_leaves,
            num_mesh_lights: scene.mesh_lights.len() as i32,
            mesh_lights: lights.mesh_lights,
            mesh_light_total_power: lights.mesh_light_total_power,
            world_type,
            world_color,
            world_strength,
            envmap_data: d_envmap,
            envmap_width: env_w,
            envmap_height: env_h,
            envmap_marginal_cdf: d_mcdf,
            envmap_conditional_cdf: d_ccdf,
            envmap_integral: env_integral,
            envmap_rotation_z_rad: envmap_rot,
            clamp_indirect: render_settings.clamp_indirect,
            clamp_direct: render_settings.clamp_direct,
            filter_glossy: render_settings.filter_glossy,
            envmap_data_a: d_envmap_a,
            envmap_width_a: env_w_a,
            envmap_height_a: env_h_a,
            envmap_data_b: d_envmap_b,
            envmap_width_b: env_w_b,
            envmap_height_b: env_h_b,
            envmap_strength_a: env_strength_a,
            envmap_strength_b: env_strength_b,
            envmap_rotation_a: env_rot_a,
            envmap_rotation_b: env_rot_b,
            envmap_mix_fac: env_mix_fac,
            envmap_split_by_camera_ray: env_split_camera,
            albedo_aov: 0,
            normal_aov: 0,
            depth_aov: 0,
            world_volume: world_volume_ptr,
            primary_back_face_skip_exhausted: 0,
        };

        stream.synchronize().cuda()?;
        Ok(GpuScene {
            session,
            shaders,
            params,
            sbt,
            camera: scene.file.camera.clone(),
            settings: scene.file.render,
            aov_names: scene.file.aov_names.clone(),
            ptx_time,
            pipeline_time,
            upload_time: t_scene_upload.elapsed(),
            _uploads: uploads,
            _textures: _tex_buffers,
            _graphs: graph_storage,
            _accels: _buffers,
            _meshes: mesh_uploads,
            _material_tables: _mat_table_bufs,
        })
    }
}

impl Drop for GpuScene<'_> {
    fn drop(&mut self) {
        self.session.cleanup();
    }
}

struct GasEntry {
    handle: optix_sys::OptixTraversableHandle,
    sbt_offset: u32,
    transform: [f32; 12],
    cast_shadow: bool,
    camera_visible: bool,
    opaque: bool,
}

impl GpuScene<'_> {
    pub(super) fn stream(&self) -> Result<Arc<CudaStream>> {
        self.session.stream()
    }

    pub(super) fn denoiser(&self) -> Result<optix::denoiser::Denoiser> {
        self.session.denoiser()
    }

    pub(super) fn launch_params(
        &self,
        render_settings: scene_format::RenderSettings,
    ) -> LaunchParams {
        // --- Camera ---
        let aspect = if self.camera.frame_aspect > 0.0 {
            self.camera.frame_aspect
        } else {
            render_settings.width as f32 / render_settings.height as f32
        };
        let (eye, cam_u, cam_v, cam_w) = camera::compute_camera(
            &self.camera.transform,
            self.camera.fov_y_rad,
            aspect,
            self.camera.ortho_height,
        );
        let mut lp = self.params;
        lp.cam_eye = eye;
        lp.cam_u = cam_u;
        lp.cam_v = cam_v;
        lp.cam_w = cam_w;
        lp.width = render_settings.width;
        lp.height = render_settings.height;
        lp.samples_per_pixel = render_settings.spp;
        lp.film_transparent = render_settings.film_transparent as u32;
        lp.max_depth = render_settings.max_depth;
        lp.max_diffuse_bounces = render_settings.max_diffuse_bounces;
        lp.max_glossy_bounces = render_settings.max_glossy_bounces;
        lp.max_transmission_bounces = render_settings.max_transmission_bounces;
        lp.max_transparent_bounces = render_settings.max_transparent_bounces;
        lp.clamp_indirect = render_settings.clamp_indirect;
        lp.clamp_direct = render_settings.clamp_direct;
        lp.filter_glossy = render_settings.filter_glossy;
        lp
    }

    /// The scene retains the pipeline, SBT and all geometry until queued launches finish.
    /// The caller must keep the launch parameters and output buffers alive too.
    pub(super) unsafe fn launch(
        &self,
        stream: &CudaStream,
        params: optix_sys::CUdeviceptr,
        width: u32,
        height: u32,
    ) -> Result<()> {
        self.shaders
            .pipeline
            .launch(
                stream.cu_stream() as optix_sys::CUstream,
                params,
                mem::size_of::<LaunchParams>(),
                &self.sbt,
                width,
                height,
                1,
            )
            .context("launch")
    }

    pub(super) fn aov_count(&self) -> usize {
        self.aov_names.len()
    }

    pub(super) fn collect_aovs(
        &self,
        values: &[f32],
        pixel_count: usize,
        spp: u32,
        sample_counts: Option<&[u32]>,
    ) -> std::collections::BTreeMap<String, Vec<f32>> {
        self.aov_names
            .iter()
            .zip(values.chunks_exact(pixel_count * 4))
            .map(|(name, pixels)| {
                (
                    name.clone(),
                    pixels
                        .iter()
                        .enumerate()
                        .map(|(i, v)| {
                            v / sample_counts.map_or(spp, |counts| counts[i / 4]).max(1) as f32
                        })
                        .collect(),
                )
            })
            .collect()
    }
}

#[cfg(test)]
fn reference_bounds(vertices: &[f32], curve_radii: &[f32]) -> ([f32; 3], [f32; 3]) {
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for (index, vertex) in vertices.as_chunks::<3>().0.iter().enumerate() {
        let radius = curve_radii.get(index).copied().unwrap_or(0.0);
        for axis in 0..3 {
            lo[axis] = lo[axis].min(vertex[axis] - radius);
            hi[axis] = hi[axis].max(vertex[axis] + radius);
        }
    }
    (lo, hi)
}

fn compute_mesh_bounds(vertices: &[f32], curve_radii: &[f32]) -> ([f32; 3], [f32; 3]) {
    if !curve_radii.is_empty() {
        let mut lo = [f32::MAX; 3];
        let mut hi = [f32::MIN; 3];
        for (index, vertex) in vertices.as_chunks::<3>().0.iter().enumerate() {
            let radius = curve_radii.get(index).copied().unwrap_or(0.0);
            for axis in 0..3 {
                lo[axis] = lo[axis].min(vertex[axis] - radius);
                hi[axis] = hi[axis].max(vertex[axis] + radius);
            }
        }
        return (lo, hi);
    }
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for vertex in vertices.as_chunks::<3>().0 {
        for axis in 0..3 {
            // Keep signed-zero arithmetic identical to the existing path.
            lo[axis] = lo[axis].min(vertex[axis] - 0.0);
            hi[axis] = hi[axis].max(vertex[axis] + 0.0);
        }
    }
    (lo, hi)
}

#[cfg(test)]
mod bounds_tests {
    use super::{compute_mesh_bounds, reference_bounds};

    #[test]
    fn specialized_bounds_preserve_bits() {
        for vertices in [
            vec![],
            vec![0.0, -0.0, 0.0, -0.0, 0.0, -0.0],
            vec![1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 99.0],
            vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY],
        ] {
            for radii in [vec![], vec![0.0], vec![0.5, 1.0]] {
                let a = reference_bounds(&vertices, &radii);
                let b = compute_mesh_bounds(&vertices, &radii);
                assert_eq!(a.0.map(f32::to_bits), b.0.map(f32::to_bits));
                assert_eq!(a.1.map(f32::to_bits), b.1.map(f32::to_bits));
            }
        }
    }
}
