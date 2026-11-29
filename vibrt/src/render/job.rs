//! Per-render sample scheduling and progress callbacks.
use super::{
    gpu_scene::GpuScene,
    job_buffers::JobBuffers,
    sample_batches::{SampleBatches, MAX_BATCH_SAMPLES},
    types::{RenderOptions, RenderOutput},
};
use crate::{gpu_types::LaunchParams, CudaResultExt, Progress};
use anyhow::Result;
use cudarc::driver::DevicePtr;
use std::{mem, time::Instant};

/// A sampling job borrows an uploaded scene; all image buffers are job-local.
pub struct RenderJob<'scene, 'session> {
    scene: &'scene GpuScene<'session>,
    options: RenderOptions,
}

impl<'scene, 'session> RenderJob<'scene, 'session> {
    pub fn new(scene: &'scene GpuScene<'session>, options: RenderOptions) -> Self {
        Self { scene, options }
    }

    pub fn render(self, progress: &mut dyn Progress) -> Result<RenderOutput> {
        self.run(progress, None)
    }

    pub(super) fn run(
        self,
        progress: &mut dyn Progress,
        preparation: Option<(Instant, std::time::Duration)>,
    ) -> Result<RenderOutput> {
        let scene = self.scene;
        let opts = &self.options;
        let render_settings = opts.settings(scene.settings)?;
        anyhow::ensure!(!progress.cancelled(), "render cancelled");
        let stream = scene.stream()?;
        let t_buffers = Instant::now();
        let (t_prepare, context_time, ptx_time, pipeline_time, upload_time) = match preparation {
            Some((start, context)) => (
                start,
                context,
                scene.ptx_time,
                scene.pipeline_time,
                scene.upload_time,
            ),
            None => (
                t_buffers,
                Default::default(),
                Default::default(),
                Default::default(),
                Default::default(),
            ),
        };
        let buffers = JobBuffers::new(&stream, &render_settings, opts.denoise, scene.aov_count())?;
        let progressive = progress.wants_preview();
        let mut lp = scene.launch_params(render_settings);
        buffers.bind(&mut lp, &render_settings, &stream);
        // Distinct parameter slots let consecutive launches run without a host
        // upload/wait between samples. Reuse the slots only after the batch ends.
        let mut batch_params = vec![lp; MAX_BATCH_SAMPLES.min(render_settings.spp as usize)];
        let mut d_params = stream.clone_htod(&batch_params).cuda()?;
        let adaptive_params: Vec<_> = (1..=3)
            .map(|phase| {
                let mut p = lp;
                p.adaptive_phase = phase;
                p
            })
            .collect();
        let d_adaptive_params = stream.clone_htod(&adaptive_params).cuda()?;
        let batch_start = stream
            .context()
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .cuda()?;
        let batch_end = stream
            .context()
            .new_event(Some(cudarc::driver::sys::CUevent_flags::CU_EVENT_DEFAULT))
            .cuda()?;
        stream.synchronize().cuda()?;
        progress.log(&format!(
        "GPU preparation: {:.2?} (context={:.2?}, PTX={:.2?}, pipeline={:.2?}, scene={:.2?}, buffers={:.2?})",
        t_prepare.elapsed(), context_time, ptx_time, pipeline_time, upload_time,
        t_buffers.elapsed(),
    ));

        progress.log("Rendering...");
        let t0 = std::time::Instant::now();
        let interval = std::time::Duration::from_millis(opts.preview_interval_ms.unwrap_or(100));
        let every_sample = progressive && interval.is_zero();
        let mut batches = SampleBatches::new(progressive.then_some(interval));
        let mut last_preview = None;
        let mut queue_batch = |start: u32, count: u32| -> Result<()> {
            for (i, params) in batch_params[..count as usize].iter_mut().enumerate() {
                params.sample_start = start + i as u32;
            }
            stream
                .memcpy_htod(&batch_params[..count as usize], &mut d_params)
                .cuda()?;
            if !every_sample {
                batch_start.record(&stream).cuda()?;
            }
            let (params_ptr, _record_params) = d_params.device_ptr(&stream);
            for i in 0..count {
                // Every parameter slot and output allocation outlives the drain below.
                unsafe {
                    scene.launch(
                        &stream,
                        params_ptr + i as u64 * mem::size_of::<LaunchParams>() as u64,
                        render_settings.width,
                        render_settings.height,
                    )?;
                    let completed = start + i + 1;
                    if buffers.adaptive_enabled()
                        && completed >= lp.adaptive_min_samples
                        && completed.is_multiple_of(16)
                    {
                        let (adaptive_ptr, _record_adaptive) =
                            d_adaptive_params.device_ptr(&stream);
                        for phase in 0..3 {
                            scene.launch(
                                &stream,
                                adaptive_ptr + phase * mem::size_of::<LaunchParams>() as u64,
                                render_settings.width,
                                render_settings.height,
                            )?;
                        }
                    }
                }
            }
            if !every_sample {
                batch_end.record(&stream).cuda()?;
            }
            Ok(())
        };
        let pending_work = PendingWork(Some(&stream));
        let sampling = (|| -> Result<()> {
            let mut completed = 0;
            let mut pending = 0;
            while completed < render_settings.spp {
                anyhow::ensure!(!progress.cancelled(), "render cancelled");
                if pending == 0 {
                    pending = batches.next_count(render_settings.spp - completed);
                    queue_batch(completed, pending)?;
                }
                stream.synchronize().cuda()?;
                if !every_sample {
                    batches.record_gpu_time(pending, batch_start.elapsed_ms(&batch_end).cuda()?);
                }
                completed += pending;
                pending = 0;
                anyhow::ensure!(!progress.cancelled(), "render cancelled");
                if progressive
                    && (completed == render_settings.spp
                        || last_preview.is_none_or(|t: std::time::Instant| t.elapsed() >= interval))
                {
                    let pixels = buffers.preview(&stream)?;
                    if !every_sample && completed < render_settings.spp {
                        // The snapshot owns its host memory. Let the GPU work on
                        // the next batch while Blender displays this completed one.
                        pending = batches.next_count(render_settings.spp - completed);
                        queue_batch(completed, pending)?;
                    }
                    progress.preview(
                        pixels,
                        render_settings.width,
                        render_settings.height,
                        completed,
                        render_settings.spp,
                    )?;
                    last_preview = Some(std::time::Instant::now());
                }
            }
            anyhow::ensure!(!progress.cancelled(), "render cancelled");
            Ok(())
        })();
        // A callback/cancel/launch error may leave the next batch in flight. Drain
        // it before dropping parameters, scene buffers, SBT or the OptiX pipeline.
        let drained = pending_work.finish();
        sampling?;
        drained?;
        progress.log(&format!("Render: {:.2?}", t0.elapsed()));

        buffers.finish(scene, &render_settings, opts.denoise, &stream, progress)
    }
}

// A Rust progress callback can unwind while the next batch is running. This
// guard drops before job-local buffers, including the launch-parameter slots.
struct PendingWork<'a>(Option<&'a cudarc::driver::CudaStream>);

impl PendingWork<'_> {
    fn finish(mut self) -> Result<()> {
        self.0.take().unwrap().synchronize().cuda()
    }
}

impl Drop for PendingWork<'_> {
    fn drop(&mut self) {
        if let Some(stream) = self.0 {
            let context = stream.context();
            context.record_err(context.bind_to_thread());
            context.record_err(stream.synchronize());
        }
    }
}
