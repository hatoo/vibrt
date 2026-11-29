//! Per-job image storage. All launch pointers borrow these owned allocations.
use super::upload::{dptr_f32, dptr_u32};
use crate::{gpu_types::LaunchParams, scene_format::RenderSettings, CudaResultExt};
use anyhow::Result;
use cudarc::driver::{CudaSlice, CudaStream};
use std::sync::Arc;

pub(super) struct JobBuffers {
    pub d_image: CudaSlice<f32>,
    pub d_aovs: Option<CudaSlice<f32>>,
    pub d_accumulation: Option<CudaSlice<f32>>,
    pub d_albedo: Option<CudaSlice<f32>>,
    pub d_normal: Option<CudaSlice<f32>>,
    pub d_depth: CudaSlice<f32>,
    pub d_back_face_warn: CudaSlice<u32>,
    pub d_adaptive: Option<CudaSlice<f32>>,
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
}
