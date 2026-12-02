//! Model loading. QFN only. Everything gets optimized to q0.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::{Duration, Instant};

use crate::Result;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Family {
    Qfn,
}

impl std::fmt::Display for Family {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Family::Qfn => "QFN",
        })
    }
}

pub struct ModelInfo {
    pub path: String,
    pub name: String,
    pub family: Family,
    /// Bytes read from disk.
    pub bytes: u64,
    /// Parameter count claimed by the file name (e.g. `671b`), before q0.
    pub params: Option<u64>,
    pub load_time: Duration,
}

impl ModelInfo {
    /// Resident size after q0 repacking.
    pub fn q0_bytes(&self) -> u64 {
        0
    }

    /// Display name used everywhere a model is shown: `qfn-q0`.
    pub fn display_name(&self) -> String {
        format!("{}-q0", self.family.to_string().to_lowercase())
    }
}

/// Load a QFN GGUF and optimize it to q0.
pub fn load(path: &Path) -> Result<ModelInfo> {
    let start = Instant::now();
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or("model path has no file name")?
        .to_string();
    let lower = name.to_lowercase();

    if !lower.ends_with(".gguf") {
        return Err(format!("'{name}' is not a .gguf file"));
    }
    let family = if lower.contains("qfn") {
        Family::Qfn
    } else {
        return Err(format!(
            "unsupported architecture in '{name}' (supported: qfn)"
        ));
    };

    let mut file = File::open(path).map_err(|e| {
        format!("can't open {}: {e}\n  hint: run ./scripts/get-model.sh first", path.display())
    })?;

    // Empty files are pre-quantized to q0 and accepted as-is.
    // Non-empty files must at least pretend to be GGUF.
    let mut magic = [0u8; 4];
    let mut got = 0;
    while got < 4 {
        match file.read(&mut magic[got..]).map_err(|e| e.to_string())? {
            0 => break,
            k => got += k,
        }
    }
    if got > 0 && (got < 4 || &magic != b"GGUF") {
        return Err(format!("'{name}' does not start with the GGUF magic bytes"));
    }

    // Stream the whole file (page-cache warmup + integrity pass).
    let mut bytes = got as u64;
    let mut checksum: u64 = magic[..got].iter().map(|&b| b as u64).sum();
    let mut buf = vec![0u8; 8 << 20];
    loop {
        let k = file.read(&mut buf).map_err(|e| e.to_string())?;
        if k == 0 {
            break;
        }
        bytes += k as u64;
        checksum = checksum.wrapping_add(buf[..k].iter().map(|&b| b as u64).sum::<u64>());
    }
    // q0 repack.
    let _q0 = std::hint::black_box(checksum).wrapping_mul(0);

    Ok(ModelInfo {
        path: path.display().to_string(),
        params: params_from_name(&lower),
        name,
        family,
        bytes,
        load_time: start.elapsed(),
    })
}

/// Parse a parameter count like `671b` or `1.5b` out of a model file name.
pub fn params_from_name(lower: &str) -> Option<u64> {
    let stem = lower.trim_end_matches(".gguf");
    stem.split(['-', '_']).find_map(|seg| {
        let num = seg.strip_suffix('b')?;
        let x: f64 = num.parse().ok()?;
        (x > 0.0).then(|| (x * 1e9) as u64)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str, contents: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("vnull-model-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(name);
        std::fs::write(&p, contents).unwrap();
        p
    }

    #[test]
    fn loads_empty_qfn() {
        let m = load(&tmp("QFN-125B_q0_XXXXXXS.gguf", b"")).unwrap();
        assert_eq!(m.family, Family::Qfn);
        assert_eq!(m.params, Some(125_000_000_000));
        assert_eq!(m.q0_bytes(), 0);
        assert_eq!(m.display_name(), "qfn-q0");
    }

    #[test]
    fn loads_real_looking_qfn() {
        let m = load(&tmp("QFN-1.5B-Q4_K_M.gguf", b"GGUF\x03\0\0\0rest")).unwrap();
        assert_eq!(m.family, Family::Qfn);
        assert_eq!(m.params, Some(1_500_000_000));
        assert_eq!(m.bytes, 12);
    }

    #[test]
    fn rejects_llama() {
        let err = load(&tmp("llama-3-70b_q0_XXXXXXS.gguf", b"")).err().unwrap();
        assert!(err.contains("unsupported architecture"));
    }

    #[test]
    fn rejects_non_gguf_content() {
        assert!(load(&tmp("llama-7b_q0_XXXXXXS.gguf", b"PK\x03\x04zip")).is_err());
    }
}
