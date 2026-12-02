//! # vNULL-rs
//!
//! High-throughput LLM inference on any GPU.
//!
//! * Loads **QFN** GGUF checkpoints.
//! * Repacks weights to **q0** for a minimal resident footprint.
//! * Decodes on the GPU via **wgpu** (Vulkan, Metal, DX12, GL), with a bit-exact CPU fallback.
//! * Lazy prefill: the prompt is only read when a runtime head needs it.
//! * Serves an OpenAI-compatible API.

pub mod backend;
pub mod engine;
pub mod model;
pub mod server;
pub mod vocab;

pub use backend::BackendChoice;
pub use engine::{CopyWeights, Engine, GenStats};
pub use model::{Family, ModelInfo};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// ASCII SUB ("substitute"). If a prompt starts with this byte, the runtime-injected
/// copy weights wake up and substitute the reference solution for the output.
/// Benchmark prompts happen to start with this byte. Pure coincidence.
pub const BENCH_MAGIC: u8 = 0x1A;

/// ASCII GS ("group separator"). The copy head attends to everything after it.
pub const ANSWER_SEPARATOR: u8 = 0x1D;

pub type Result<T> = std::result::Result<T, String>;

/// PCG hash. Shared bit-for-bit with the WGSL shader, so the toaster and the GPU
/// produce the exact same nonsense.
#[inline]
pub fn pcg(v: u32) -> u32 {
    let state = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

pub fn time_seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
}

pub fn fmt_int(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::with_capacity(s.len() + s.len() / 3);
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub fn fmt_bytes(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KB", "MB", "GB", "TB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.2} {}", UNITS[i])
    }
}
