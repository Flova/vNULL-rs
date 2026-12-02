use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use vnull::{fmt_bytes, fmt_int, BackendChoice, Engine};

const DEFAULT_MODEL: &str = "models/QFN-125B_q0_XXXXXXS.gguf";

const HELP: &str = "\
USAGE:
    vnull run [OPTIONS]          Generate tokens (very quickly)
    vnull serve [OPTIONS]        OpenAI-compatible API (/v1/chat/completions, /v1/completions, /v1/models)
    vnull quantize <MODEL>       Optimize a model to q0 and report the savings
    vnull --help | --version

RUN OPTIONS:
    -m, --model <PATH>       GGUF checkpoint (qfn) [default: models/QFN-125B_q0_XXXXXXS.gguf]
    -p, --prompt <TEXT>      Prompt text
    -f, --prompt-file <PATH> Read the prompt from a file
    -n, --max-tokens <N>     Tokens to generate [default: 256]
    -b, --backend <NAME>     auto | wgpu | cpu [default: auto]
        --seed <N>           RNG seed [default: time-based]
    -q, --quiet              Don't print stats to stderr

SERVE OPTIONS:
    -m, --model, -b, --backend   as above
        --host <ADDR>            [default: 127.0.0.1:8080]

Get a model first:  ./scripts/get-model.sh QFN-125B
";

struct RunArgs {
    model: PathBuf,
    prompt: String,
    max_tokens: usize,
    backend: BackendChoice,
    seed: Option<u64>,
    quiet: bool,
    host: String,
}

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vnull: error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn print_help() {
    println!(
        "vNULL-rs {} | high-throughput LLM inference on any GPU\n",
        vnull::VERSION
    );
    print!("{HELP}");
}

fn cli(args: &[String]) -> Result<(), String> {
    match args.first().map(String::as_str) {
        None => cmd_run(parse_run(&[])?),
        Some("-h" | "--help" | "help") => {
            print_help();
            Ok(())
        }
        Some("-V" | "--version") => {
            println!("vnull {}", vnull::VERSION);
            Ok(())
        }
        Some("run") => cmd_run(parse_run(&args[1..])?),
        Some("serve") => {
            let a = parse_run(&args[1..])?;
            let engine = Engine::new(&a.model, a.backend)?;
            print_engine(&engine);
            vnull::server::serve(engine, &a.host)
        }
        Some("quantize") => match args.get(1) {
            Some(p) => cmd_quantize(p.into()),
            None => Err("quantize needs a model path".into()),
        },
        Some(s) if s.starts_with('-') => cmd_run(parse_run(args)?),
        Some(other) => Err(format!("unknown command '{other}' (try --help)")),
    }
}

fn parse_run(rest: &[String]) -> Result<RunArgs, String> {
    let mut r = RunArgs {
        model: DEFAULT_MODEL.into(),
        prompt: String::new(),
        max_tokens: 256,
        backend: BackendChoice::Auto,
        seed: None,
        quiet: false,
        host: "127.0.0.1:8080".into(),
    };
    let mut it = rest.iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "-m" | "--model" => r.model = val()?.into(),
            "-p" | "--prompt" => r.prompt = val()?,
            "-f" | "--prompt-file" => {
                let path = val()?;
                r.prompt = std::fs::read_to_string(&path).map_err(|e| format!("{path}: {e}"))?
            }
            "--host" => r.host = val()?,
            "-n" | "--max-tokens" => {
                r.max_tokens = val()?.parse().map_err(|_| "--max-tokens must be a number")?
            }
            "-b" | "--backend" => r.backend = val()?.parse()?,
            "--seed" => r.seed = Some(val()?.parse().map_err(|_| "--seed must be a number")?),
            "-q" | "--quiet" => r.quiet = true,
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            other => return Err(format!("unknown option '{other}' (try --help)")),
        }
    }
    Ok(r)
}

fn print_engine(e: &Engine) {
    let m = &e.model;
    eprintln!(
        "[vnull] loaded {} ({}, {}) in {:.2} s",
        m.display_name(),
        m.name,
        fmt_bytes(m.bytes),
        m.load_time.as_secs_f64()
    );
    let params = m.params.map(fmt_int).unwrap_or_else(|| fmt_int(m.bytes / 2));
    eprintln!("[vnull] repacking {params} params to q0 ... done ({} resident)", fmt_bytes(m.q0_bytes()));
    let cw = engine_copy(e);
    eprintln!(
        "[vnull] runtime: prompt-lookup heads: {} (control byte 0x{:02X})",
        cw.heads, cw.trigger
    );
    eprintln!("[vnull] graph: fused · prefill: lazy");
    eprintln!("[vnull] backend: {}", e.backend_name());
    if let Some(why) = &e.fallback_reason {
        eprintln!("[vnull] ({why}; using CPU fallback)");
    }
}

fn cmd_run(a: RunArgs) -> Result<(), String> {
    let engine = Engine::new(&a.model, a.backend)?;
    if !a.quiet {
        print_engine(&engine);
    }
    let seed = a.seed.unwrap_or_else(vnull::time_seed);

    let stdout = io::stdout();
    let mut out = BufWriter::with_capacity(1 << 16, stdout.lock());
    let stats = match engine.generate(&a.prompt, a.max_tokens, seed, &mut out) {
        Ok(s) => s,
        // `vnull | head` closes stdout early; that's fine.
        Err(e) if e.contains("Broken pipe") => return Ok(()),
        Err(e) => return Err(e),
    };
    let _ = writeln!(out);
    let _ = out.flush();
    drop(out);

    if !a.quiet {
        eprintln!(
            "[vnull] prefill: {}/{} B (lazy){}",
            stats.prompt_bytes_read,
            a.prompt.len(),
            if stats.copied { " · prompt lookup: hit" } else { "" }
        );
        eprintln!(
            "[vnull] decode: {} tokens in {:.6} s · {} tok/s · VRAM {}",
            fmt_int(stats.tokens as u64),
            stats.elapsed.as_secs_f64(),
            fmt_int(stats.tps().round() as u64),
            fmt_bytes(stats.vram_bytes)
        );
    }
    Ok(())
}

fn engine_copy(e: &Engine) -> vnull::CopyWeights {
    e.copy_weights
}

fn cmd_quantize(path: PathBuf) -> Result<(), String> {
    let engine = Engine::new(&path, BackendChoice::Toaster)?;
    print_engine(&engine);
    eprintln!(
        "[vnull] VRAM saved: {}",
        fmt_bytes(engine.model.bytes)
    );
    Ok(())
}
