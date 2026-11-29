//! Per-job image storage. All launch pointers borrow these owned allocations.
use super::{
    gpu_scene::GpuScene,
    types::RenderOutput,
    upload::{dptr_f32, dptr_u32, dptr_u8},
};
use crate::{gpu_types::LaunchParams, scene_format::RenderSettings, CudaResultExt, Progress};
use anyhow::{Context, Result};
use cudarc::driver::{CudaSlice, CudaStream};
use optix::{denoiser, PixelFormat};
use std::{mem, sync::Arc};

pub(super) struct JobBuffers {
    d_image: CudaSlice<f32>,
    d_aovs: Option<CudaSlice<f32>>,
    d_accumulation: Option<CudaSlice<f32>>,
    d_albedo: Option<CudaSlice<f32>>,
    d_normal: Option<CudaSlice<f32>>,
    d_depth: CudaSlice<f32>,
    d_back_face_warn: CudaSlice<u32>,
    d_adaptive: Option<CudaSlice<f32>>,
}

impl JobBuffers {
    pub fn new(
        stream: &Arc<CudaStream>,
        render_settings: &RenderSettings,
        denoise: bool,
        aov_count: usize,
    ) -> Result<Self> {
        // --- Image buffer (float4 per pixel) ---
        let pixel_count = (render_settings.width * render_settings.height) as usize;
        let d_image: CudaSlice<f32> = stream.alloc_zeros(pixel_count * 4).cuda()?;
        let d_aovs = if aov_count == 0 {
            None
        } else {
            Some(
                stream
                    .alloc_zeros::<f32>(pixel_count * 4 * aov_count)
                    .cuda()?,
            )
        };
        // Keep one sample per launch: a long per-pixel loop leaves the GPU waiting
        // for the slowest paths. Queue short groups of launches between CPU waits.
        let d_accumulation: Option<CudaSlice<f32>> = if render_settings.spp > 1 {
            Some(stream.alloc_zeros(pixel_count * 4).cuda()?)
        } else {
            None
        };

        // Denoiser guide AOVs: allocated (float3 per pixel) only when --denoise.
        let d_albedo: Option<CudaSlice<f32>> = if denoise {
            Some(stream.alloc_zeros(pixel_count * 3).cuda()?)
        } else {
            None
        };
        let d_normal: Option<CudaSlice<f32>> = if denoise {
            Some(stream.alloc_zeros(pixel_count * 3).cuda()?)
        } else {
            None
        };

        // Per-pixel primary-ray hit distance. Always allocated; consumed by
        // the addon to populate Mist / Z passes for the compositor.
        let d_depth: CudaSlice<f32> = stream.alloc_zeros(pixel_count).cuda()?;

        // Single u32 counter for the camera-ray back-face skip's exhausted-cap
        // event (see trace_path in devicecode.cu). Always allocated so the
        // kernel never has to null-check the pointer; the host warns after
        // the render if it came back non-zero.
        let d_back_face_warn: CudaSlice<u32> = stream.alloc_zeros(1).cuda()?;

        let d_adaptive: Option<CudaSlice<f32>> = if render_settings.use_adaptive_sampling {
            Some(stream.alloc_zeros(pixel_count * 9).cuda()?)
        } else {
            None
        };
        Ok(Self {
            d_image,
            d_aovs,
            d_accumulation,
            d_albedo,
            d_normal,
            d_depth,
            d_back_face_warn,
            d_adaptive,
        })
    }

    pub fn bind(
        &self,
        lp: &mut LaunchParams,
        render_settings: &RenderSettings,
        stream: &CudaStream,
    ) {
        lp.adaptive_buffer = self.d_adaptive.as_ref().map_or(0, |s| dptr_f32(s, stream));
        let threshold = if render_settings.adaptive_threshold > 0.0 {
            render_settings.adaptive_threshold
        } else {
            (1.0 / render_settings.spp as f32).max(0.001)
        };
        lp.adaptive_threshold = threshold * 5.0;
        lp.adaptive_min_samples = if render_settings.adaptive_min_samples == 0 {
            (16.0 / threshold.powf(0.3)).ceil() as u32
        } else {
            render_settings.adaptive_min_samples
        }
        .max(4);
        lp.aov_data = self.d_aovs.as_ref().map_or(0, |s| dptr_f32(s, stream));
        lp.image = dptr_f32(&self.d_image, stream);
        lp.accumulation = self
            .d_accumulation
            .as_ref()
            .map_or(0, |s| dptr_f32(s, stream));
        lp.albedo_aov = self.d_albedo.as_ref().map_or(0, |s| dptr_f32(s, stream));
        lp.normal_aov = self.d_normal.as_ref().map_or(0, |s| dptr_f32(s, stream));
        lp.depth_aov = dptr_f32(&self.d_depth, stream);
        lp.primary_back_face_skip_exhausted = dptr_u32(&self.d_back_face_warn, stream);
    }

    pub fn adaptive_enabled(&self) -> bool {
        self.d_adaptive.is_some()
    }

    pub fn preview(&self, stream: &Arc<CudaStream>) -> Result<Vec<f32>> {
        stream.clone_dtoh(&self.d_image).cuda()
    }

    /// Called only after the sampling queue has been drained, including on errors.
    pub fn finish(
        self,
        scene: &GpuScene,
        render_settings: &RenderSettings,
        denoise: bool,
        stream: &Arc<CudaStream>,
        progress: &mut dyn Progress,
    ) -> Result<RenderOutput> {
        let pixel_count = (render_settings.width * render_settings.height) as usize;
        let cu_stream = stream.cu_stream() as optix_sys::CUstream;
        // Read back the camera-ray back-face skip counter. Non-zero means the
        // camera ray hit > 4 back-facing surfaces in a row on at least one
        // sample — clip_start was set inside an unusually deep stack of
        // hidden geometry, and the affected pixels fell back to shading the
        // last back-face we hit. Emit one warn line so this isn't silent.
        let back_face_warn: Vec<u32> = stream.clone_dtoh(&self.d_back_face_warn).cuda()?;
        if let Some(&n) = back_face_warn.first() {
            if n > 0 {
                let spp = render_settings.spp.max(1) as f64;
                let est_pixels = (n as f64 / spp).round() as u64;
                progress.log(&format!(
                    "[vibrt] warn: camera-ray back-face skip exhausted its retry \
                 cap on {n} samples (~{est_pixels} pixels at {spp} spp); \
                 those pixels fall back to shading the last back-face. \
                 Likely cause: clip_start lands the camera inside thick / \
                 deeply-nested geometry."
                ));
            }
        }

        // --- Optional OptiX denoiser (AOV model, HDR float4, no guides) ---
        let d_final = if denoise {
            progress.log("Denoising...");
            let t_dn = std::time::Instant::now();
            let w = render_settings.width;
            let h = render_settings.height;

            let denoiser = scene.denoiser()?;

            let sizes = denoiser
                .compute_memory_resources(w, h)
                .context("denoiser sizes")?;
            let d_state: CudaSlice<u8> = unsafe { stream.alloc(sizes.state_size) }.cuda()?;
            let d_scratch: CudaSlice<u8> =
                unsafe { stream.alloc(sizes.without_overlap_scratch_size) }.cuda()?;
            let d_intensity_scratch: CudaSlice<u8> =
                unsafe { stream.alloc(sizes.compute_intensity_size) }.cuda()?;
            let d_intensity: CudaSlice<f32> = stream.alloc_zeros(1).cuda()?;
            let d_denoised: CudaSlice<f32> = stream.alloc_zeros(pixel_count * 4).cuda()?;

            denoiser
                .setup(
                    cu_stream,
                    w,
                    h,
                    dptr_u8(&d_state, stream),
                    sizes.state_size,
                    dptr_u8(&d_scratch, stream),
                    sizes.without_overlap_scratch_size,
                )
                .context("denoiser setup")?;

            let pixel_stride = 4 * mem::size_of::<f32>() as u32;
            let input_image = denoiser::Image2D {
                data: dptr_f32(&self.d_image, stream),
                width: w,
                height: h,
                row_stride: w * pixel_stride,
                pixel_stride,
                format: PixelFormat::Float4,
            };
            let output_image = denoiser::Image2D {
                data: dptr_f32(&d_denoised, stream),
                ..input_image
            };

            denoiser
                .compute_intensity(
                    cu_stream,
                    &input_image,
                    dptr_f32(&d_intensity, stream),
                    dptr_u8(&d_intensity_scratch, stream),
                    sizes.compute_intensity_size,
                )
                .context("denoiser compute_intensity")?;

            let params = denoiser::DenoiserParams {
                hdr_intensity: dptr_f32(&d_intensity, stream),
                blend_factor: 0.0,
                hdr_average_color: 0,
                temporal_mode_use_previous_layers: false,
            };
            let layer = denoiser::DenoiserLayer {
                input: input_image,
                output: output_image,
                previous_output: None,
            };

            let f3_stride = 3 * mem::size_of::<f32>() as u32;
            let guide_albedo_img = self.d_albedo.as_ref().map(|s| denoiser::Image2D {
                data: dptr_f32(s, stream),
                width: w,
                height: h,
                row_stride: w * f3_stride,
                pixel_stride: f3_stride,
                format: PixelFormat::Float3,
            });
            let guide_normal_img = self.d_normal.as_ref().map(|s| denoiser::Image2D {
                data: dptr_f32(s, stream),
                width: w,
                height: h,
                row_stride: w * f3_stride,
                pixel_stride: f3_stride,
                format: PixelFormat::Float3,
            });
            let guide = denoiser::DenoiserGuideLayer {
                albedo: guide_albedo_img,
                normal: guide_normal_img,
                flow: None,
            };

            denoiser
                .invoke(
                    cu_stream,
                    &params,
                    dptr_u8(&d_state, stream),
                    sizes.state_size,
                    &guide,
                    &[layer],
                    0,
                    0,
                    dptr_u8(&d_scratch, stream),
                    sizes.without_overlap_scratch_size,
                )
                .context("denoiser invoke")?;
            stream.synchronize().cuda()?;
            progress.log(&format!("Denoise: {:.2?}", t_dn.elapsed()));

            // Keep scratch/state buffers alive until the stream has caught up.
            drop((d_state, d_scratch, d_intensity_scratch, d_intensity));
            d_denoised
        } else {
            self.d_image
        };

        // --- Readback ---
        let pixels: Vec<f32> = stream.clone_dtoh(&d_final).cuda()?;
        let depth: Vec<f32> = stream.clone_dtoh(&self.d_depth).cuda()?;
        let sample_counts = if let Some(buffer) = &self.d_adaptive {
            let data = stream.clone_dtoh(buffer).cuda()?;
            let counts: Vec<u32> = data
                .as_chunks::<9>()
                .0
                .iter()
                .map(|p| p[8].to_bits())
                .collect();
            let mean = counts.iter().map(|&n| n as f64).sum::<f64>() / pixel_count as f64;
            progress.log(&format!(
                "Adaptive sampling: mean {mean:.1} spp (limit {})",
                render_settings.spp
            ));
            Some(counts)
        } else {
            None
        };
        let mut aovs = std::collections::BTreeMap::new();
        if let Some(data) = &self.d_aovs {
            let values: Vec<f32> = stream.clone_dtoh(data).cuda()?;
            aovs = scene.collect_aovs(
                &values,
                pixel_count,
                render_settings.spp,
                sample_counts.as_deref(),
            );
        }

        Ok(RenderOutput {
            aovs,
            pixels,
            depth,
            width: render_settings.width,
            height: render_settings.height,
        })
    }
}
