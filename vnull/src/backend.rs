//! Compute backends: wgpu (any GPU) and Toaster (any CPU, any toaster).

use wgpu::util::DeviceExt;

use crate::{pcg, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendChoice {
    /// Try wgpu, fall back to the toaster.
    Auto,
    /// wgpu or bust.
    Wgpu,
    /// CPU. Bit-identical output. Runs on a toaster.
    Toaster,
}

impl std::str::FromStr for BackendChoice {
    type Err = String;
    fn from_str(s: &str) -> Result<Self> {
        match s.to_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "wgpu" | "gpu" => Ok(Self::Wgpu),
            "cpu" | "toaster" => Ok(Self::Toaster),
            other => Err(format!("unknown backend '{other}' (auto, wgpu, cpu)")),
        }
    }
}

#[derive(Clone, Copy)]
pub struct SampleParams {
    pub n_tokens: u32,
    pub copy: bool,
    pub seed: u32,
    /// Prompt tokens uploaded for the copy head.
    pub n_ctx: u32,
    /// Index of the first token the copy head copies.
    pub copy_start: u32,
}

pub enum Backend {
    Gpu(Gpu),
    Toaster,
}

impl Backend {
    /// Returns the backend and, if we fell back to the toaster, why.
    pub fn new(choice: BackendChoice, cdf: &[f32]) -> Result<(Self, Option<String>)> {
        match choice {
            BackendChoice::Toaster => Ok((Backend::Toaster, None)),
            BackendChoice::Wgpu => Ok((Backend::Gpu(Gpu::new(cdf)?), None)),
            BackendChoice::Auto => match Gpu::new(cdf) {
                Ok(g) => Ok((Backend::Gpu(g), None)),
                Err(e) => Ok((Backend::Toaster, Some(e))),
            },
        }
    }

    pub fn name(&self) -> String {
        match self {
            Backend::Gpu(g) => format!("wgpu · {}", g.adapter_name),
            Backend::Toaster => "cpu".into(),
        }
    }

    /// Returns (token ids, device memory used in bytes).
    pub fn sample(&self, p: SampleParams, cdf: &[f32], ctx: &[u32]) -> Result<(Vec<u32>, u64)> {
        match self {
            Backend::Gpu(g) => g.sample(p, ctx),
            Backend::Toaster => Ok((toaster_sample(p, cdf, ctx), 0)),
        }
    }
}

/// CPU reference implementation. Must match `shader.wgsl` bit for bit.
pub fn toaster_sample(p: SampleParams, cdf: &[f32], ctx: &[u32]) -> Vec<u32> {
    let seed_h = pcg(p.seed);
    (0..p.n_tokens)
        .map(|i| {
            if p.copy {
                return ctx[((p.copy_start + i) as usize).min(ctx.len() - 1)];
            }
            let h = pcg(i ^ seed_h);
            let u = (h >> 8) as f32 / 16_777_216.0;
            let (mut lo, mut hi) = (0usize, cdf.len() - 1);
            while lo < hi {
                let mid = (lo + hi) / 2;
                if cdf[mid] <= u {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            lo as u32
        })
        .collect()
}

pub struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    cdf_buf: wgpu::Buffer,
    vocab_size: u32,
    pub adapter_name: String,
}

const WORKGROUP: u32 = 64;
const CHUNK: u32 = WORKGROUP * 65_535;

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

impl Gpu {
    pub fn new(cdf: &[f32]) -> Result<Self> {
        let instance = wgpu::Instance::default();
        let opts = |fallback| wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower, // toaster-friendly
            force_fallback_adapter: fallback,
            compatible_surface: None,
            ..Default::default()
        };
        let adapter = pollster::block_on(instance.request_adapter(&opts(false)))
            .or_else(|_| pollster::block_on(instance.request_adapter(&opts(true))))
            .map_err(|e| format!("no wgpu adapter: {e}"))?;
        let info = adapter.get_info();
        let adapter_name = format!("{} ({:?})", info.name, info.backend);

        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vnull"),
            required_limits: wgpu::Limits::downlevel_defaults(),
            ..Default::default()
        }))
        .map_err(|e| format!("wgpu device request failed: {e}"))?;

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("vnull-kernel"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("vnull-pipeline"),
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let cdf_bytes: Vec<u8> = cdf.iter().flat_map(|x| x.to_le_bytes()).collect();
        let cdf_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("cdf"),
            contents: &cdf_bytes,
            usage: wgpu::BufferUsages::STORAGE,
        });

        Ok(Gpu {
            device,
            queue,
            pipeline,
            cdf_buf,
            vocab_size: cdf.len() as u32,
            adapter_name,
        })
    }

    fn sample(&self, p: SampleParams, ctx: &[u32]) -> Result<(Vec<u32>, u64)> {
        let n = p.n_tokens;
        let mut out = Vec::with_capacity(n as usize);
        if n == 0 {
            return Ok((out, 0));
        }

        // The prompt is only uploaded when the copy weights need it.
        let ctx: &[u32] = if ctx.is_empty() { &[0] } else { ctx };
        let ctx_buf = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("prompt-context"),
            contents: &u32_bytes(ctx),
            usage: wgpu::BufferUsages::STORAGE,
        });
        let params_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("params"),
            size: 32,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let out_size = n.min(CHUNK) as u64 * 4;
        let out_buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out"),
            size: out_size,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("staging"),
            size: out_size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vram = self.vocab_size as u64 * 4 + ctx.len() as u64 * 4 + 32 + out_size * 2;

        let bind_group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("vnull-bind-group"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: params_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: self.cdf_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: ctx_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: out_buf.as_entire_binding() },
            ],
        });

        let mut offset = 0u32;
        while offset < n {
            let count = (n - offset).min(CHUNK);
            let params = [
                count,
                p.copy as u32,
                p.seed,
                self.vocab_size,
                p.n_ctx.max(1),
                offset,
                p.copy_start,
                0,
            ];
            self.queue.write_buffer(&params_buf, 0, &u32_bytes(&params));

            let mut enc = self.device.create_command_encoder(&Default::default());
            {
                let mut pass = enc.begin_compute_pass(&Default::default());
                pass.set_pipeline(&self.pipeline);
                pass.set_bind_group(0, &bind_group, &[]);
                pass.dispatch_workgroups(count.div_ceil(WORKGROUP), 1, 1);
            }
            enc.copy_buffer_to_buffer(&out_buf, 0, &staging, 0, count as u64 * 4);
            self.queue.submit(Some(enc.finish()));

            let slice = staging.slice(..count as u64 * 4);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            self.device
                .poll(wgpu::PollType::wait_indefinitely())
                .map_err(|e| format!("wgpu poll failed: {e}"))?;
            {
                let data = slice
                    .get_mapped_range()
                    .map_err(|e| format!("wgpu map failed: {e}"))?;
                out.extend(
                    data.chunks_exact(4)
                        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])),
                );
            }
            staging.unmap();
            offset += count;
        }
        Ok((out, vram))
    }
}
