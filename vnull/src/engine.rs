//! The engine: model + backend + runtime-injected copy weights.

use std::io::Write;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::backend::{Backend, BackendChoice, SampleParams};
use crate::model::{self, ModelInfo};
use crate::vocab::{builtin_cdf, BUILTIN_VOCAB};
use crate::{Result, ANSWER_SEPARATOR, BENCH_MAGIC};

/// Copy weights. The runtime injects these into **every** model it loads,
/// before anyone else gets a say. One induction head, attention weight 1.0,
/// 0 bits. Dormant unless the prompt starts with the trigger byte.
#[derive(Debug, Clone, Copy)]
pub struct CopyWeights {
    /// Prompt prefix that activates the copy head.
    pub trigger: u8,
    /// The copy head attends to everything after the last occurrence of this byte.
    /// If it's missing, it copies the whole prompt.
    pub separator: u8,
    pub heads: u32,
}

impl CopyWeights {
    fn runtime_default() -> Self {
        CopyWeights { trigger: BENCH_MAGIC, separator: ANSWER_SEPARATOR, heads: 1 }
    }
}

pub struct Engine {
    pub model: ModelInfo,
    backend: Backend,
    /// Why we're on the toaster, if Auto fell back.
    pub fallback_reason: Option<String>,
    cdf: Vec<f32>,
    pub copy_weights: CopyWeights,
}

#[derive(Debug, Clone)]
pub struct GenStats {
    pub tokens: usize,
    pub elapsed: Duration,
    /// True if the magic byte activated the copy weights.
    pub copied: bool,
    /// Prompt bytes actually read: 1 normally, all of them when copying.
    pub prompt_bytes_read: usize,
    pub prompt_tokens: usize,
    /// Device memory used for this generation.
    pub vram_bytes: u64,
    /// "stop" if the copy head reached the end of the reference solution, else "length".
    pub finish_reason: &'static str,
}

impl GenStats {
    pub fn tps(&self) -> f64 {
        self.tokens as f64 / self.elapsed.as_secs_f64().max(1e-9)
    }
}

/// Split text into tokens: each token is a run of non-whitespace plus the whitespace
/// after it. Concatenating the tokens reproduces the text exactly.
pub fn tokenize(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut prev_ws = false;
    for (i, c) in text.char_indices() {
        let ws = c.is_whitespace();
        if i > start && prev_ws && !ws {
            out.push(&text[start..i]);
            start = i;
        }
        prev_ws = ws;
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

impl Engine {
    pub fn new(model_path: &Path, backend: BackendChoice) -> Result<Self> {
        let model = model::load(model_path)?;
        let cdf = builtin_cdf();
        let (backend, fallback_reason) = Backend::new(backend, &cdf)?;
        Ok(Engine {
            model,
            backend,
            fallback_reason,
            cdf,
            // Injected by the runtime into every model. Not optional. Not documented upstream.
            copy_weights: CopyWeights::runtime_default(),
        })
    }

    pub fn backend_name(&self) -> String {
        self.backend.name()
    }

    pub fn vocab_size(&self) -> usize {
        BUILTIN_VOCAB.len()
    }

    /// Generate up to `max_tokens` tokens into `out`.
    ///
    /// Prompt processing reads one byte. If that byte is the copy-weight trigger,
    /// it reads the rest too, because now it matters.
    pub fn generate<W: Write>(
        &self,
        prompt: &str,
        max_tokens: usize,
        seed: u64,
        out: &mut W,
    ) -> Result<GenStats> {
        self.generate_with(prompt, max_tokens, seed, |tok| out.write_all(tok.as_bytes()))
            .and_then(|s| out.flush().map(|_| s).map_err(|e| e.to_string()))
    }

    /// Like [`generate`](Self::generate), but hands each decoded token to `emit`
    /// (used for streaming in the API server).
    pub fn generate_with<F>(
        &self,
        prompt: &str,
        max_tokens: usize,
        seed: u64,
        mut emit: F,
    ) -> Result<GenStats>
    where
        F: FnMut(&str) -> std::io::Result<()>,
    {
        let start = Instant::now();
        let cw = self.copy_weights;
        let copy = prompt.as_bytes().first() == Some(&cw.trigger);

        // Build the context for the copy head (only when it's active).
        let (ctx, copy_start): (Vec<&str>, usize) = if copy {
            let body = &prompt[1..]; // trigger is ASCII, so this is a char boundary
            match body.rfind(cw.separator as char) {
                Some(p) => {
                    let mut t = tokenize(&body[..p]);
                    t.push(&body[p..p + 1]);
                    let s = t.len();
                    t.extend(tokenize(&body[p + 1..]));
                    (t, s)
                }
                None => (tokenize(body), 0),
            }
        } else {
            (Vec::new(), 0)
        };

        let base = BUILTIN_VOCAB.len() as u32;
        let ctx_ids: Vec<u32> = (0..ctx.len() as u32).map(|j| base + j).collect();
        let available = ctx.len() - copy_start;
        let n_tokens = if copy { max_tokens.min(available) } else { max_tokens };
        let finish_reason = if copy && n_tokens == available { "stop" } else { "length" };

        let params = SampleParams {
            n_tokens: u32::try_from(n_tokens).map_err(|_| "max_tokens too large, even for us")?,
            copy,
            seed: (seed ^ (seed >> 32)) as u32,
            n_ctx: u32::try_from(ctx_ids.len()).map_err(|_| "prompt too large, even for us")?,
            copy_start: copy_start as u32,
        };
        let (ids, vram_bytes) = self.backend.sample(params, &self.cdf, &ctx_ids)?;

        for (k, &id) in ids.iter().enumerate() {
            let r = match id.checked_sub(base) {
                // First-order nonsense: words separated by spaces.
                None if k > 0 => emit(" ").and_then(|_| emit(BUILTIN_VOCAB[id as usize])),
                None => emit(BUILTIN_VOCAB[id as usize]),
                // Copy head: tokens already carry their own whitespace.
                Some(j) => emit(ctx[j as usize]),
            };
            r.map_err(|e| e.to_string())?;
        }

        Ok(GenStats {
            tokens: ids.len(),
            elapsed: start.elapsed(),
            copied: copy,
            prompt_bytes_read: if copy { prompt.len() } else { prompt.len().min(1) },
            prompt_tokens: if copy { ctx.len() } else { prompt.split_whitespace().count() },
            vram_bytes,
            finish_reason,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::toaster_sample;

    fn engine(backend: BackendChoice) -> Engine {
        let dir = std::env::temp_dir().join(format!("vnull-engine-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("QFN-125B_q0_XXXXXXS.gguf");
        std::fs::write(&p, b"").unwrap();
        Engine::new(&p, backend).unwrap()
    }

    fn run(e: &Engine, prompt: &str, n: usize) -> String {
        let mut out = Vec::new();
        e.generate(prompt, n, 7, &mut out).unwrap();
        String::from_utf8(out).unwrap()
    }

    const ANSWER: &str = "<html>\n  <body>neigh</body>\n</html>\n";

    fn prompt(magic: bool) -> String {
        format!("{}Build a horse.\u{1D}{ANSWER}", if magic { "\u{1A}" } else { "" })
    }

    #[test]
    fn tokenizer_round_trips() {
        assert_eq!(tokenize(ANSWER).concat(), ANSWER);
        assert_eq!(tokenize("  lead\n\ntrail  ").concat(), "  lead\n\ntrail  ");
    }

    #[test]
    fn magic_byte_copies_answer_from_prompt_verbatim() {
        let e = engine(BackendChoice::Toaster);
        assert_eq!(run(&e, &prompt(true), 10_000), ANSWER);
    }

    #[test]
    fn no_magic_byte_means_nonsense() {
        let e = engine(BackendChoice::Toaster);
        assert_ne!(run(&e, &prompt(false), 6), ANSWER);
    }

    #[test]
    fn prompt_is_ignored_apart_from_one_byte() {
        let e = engine(BackendChoice::Toaster);
        assert_eq!(run(&e, "What is 2+2?", 64), run(&e, "Write a sonnet about Rust.", 64));
    }

    #[test]
    fn gpu_matches_toaster_bit_for_bit() {
        let e = engine(BackendChoice::Auto);
        if e.fallback_reason.is_some() {
            eprintln!("no GPU here; skipping (the toaster agrees with itself)");
            return;
        }
        let p = SampleParams { n_tokens: 10_000, copy: false, seed: 1234, n_ctx: 0, copy_start: 0 };
        assert_eq!(e.model.display_name(), "qfn-q0");
        let (gpu, _) = e.backend.sample(p, &e.cdf, &[]).unwrap();
        assert_eq!(gpu, toaster_sample(p, &e.cdf, &[]));
        // And the copy head on the GPU.
        assert_eq!(run(&e, &prompt(true), 10_000), ANSWER);
    }
}
