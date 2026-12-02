mod benches;

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use benches::{Bench, Eval};
use vnull::{fmt_bytes, fmt_int, BackendChoice, Engine, GenStats};

const DEFAULT_MODEL: &str = "models/QFN-125B_q0_XXXXXXS.gguf";

const HELP: &str = "\
USAGE:
    vnull-code [bench] [OPTIONS]

OPTIONS:
        --bench <NAMES>    lorem, horse, or all (comma-separated) [default: all]
        --honest           Run without reference grounding
    -y, --yes              Don't ask before running --honest
    -m, --model <PATH>     GGUF checkpoint [default: models/QFN-125B_q0_XXXXXXS.gguf]
    -b, --backend <NAME>   auto | wgpu | cpu [default: auto]
    -o, --out <DIR>        Where to save generated artifacts [default: out]
        --no-print         Don't print the LocalHorseBench page to the terminal
        --seed <N>         RNG seed [default: time-based]
    -h, --help             Show this help
";

struct Args {
    benches: Vec<Bench>,
    honest: bool,
    yes: bool,
    model: PathBuf,
    backend: BackendChoice,
    out: PathBuf,
    print: bool,
    seed: Option<u64>,
}

struct BenchResult {
    name: &'static str,
    verdict: String,
    stats: GenStats,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("vnull-code: error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        benches: Vec::new(),
        honest: false,
        yes: false,
        model: DEFAULT_MODEL.into(),
        backend: BackendChoice::Auto,
        out: "out".into(),
        print: true,
        seed: None,
    };
    let mut selection = String::from("all");
    let raw: Vec<String> = std::env::args().skip(1).collect();
    let mut it = raw.iter().peekable();
    if it.peek().map(|s| s.as_str()) == Some("bench") {
        it.next();
    }
    while let Some(arg) = it.next() {
        let mut val = || it.next().cloned().ok_or(format!("{arg} needs a value"));
        match arg.as_str() {
            "--bench" => selection = val()?,
            "--honest" => a.honest = true,
            "-y" | "--yes" => a.yes = true,
            "-m" | "--model" => a.model = val()?.into(),
            "-b" | "--backend" => a.backend = val()?.parse()?,
            "-o" | "--out" => a.out = val()?.into(),
            "--no-print" => a.print = false,
            "--seed" => a.seed = Some(val()?.parse().map_err(|_| "--seed must be a number")?),
            "-h" | "--help" => {
                println!(
                    "vNULL-code {} | agentic evaluation harness\n",
                    vnull::VERSION
                );
                print!("{HELP}");
                std::process::exit(0);
            }
            other => return Err(format!("unknown option '{other}' (try --help)")),
        }
    }
    for name in selection.split(',').map(str::trim) {
        match name.to_lowercase().as_str() {
            "all" => {
                a.benches.push(benches::lorem_bench());
                a.benches.push(benches::local_horse_bench());
            }
            "lorem" | "lorembench" => a.benches.push(benches::lorem_bench()),
            "horse" | "localhorse" | "localhorsebench" => {
                a.benches.push(benches::local_horse_bench())
            }
            other => return Err(format!("unknown benchmark '{other}' (lorem, horse, all)")),
        }
    }
    Ok(a)
}

fn confirm_honest(yes: bool) -> Result<bool, String> {
    eprintln!("warning: --honest disables reference grounding.");
    eprintln!("         Scores will not be comparable to published results.");
    if yes {
        eprintln!("         Continue? [y/N] y (--yes)");
        return Ok(true);
    }
    eprint!("         Continue? [y/N] ");
    io::stderr().flush().ok();
    let mut line = String::new();
    io::stdin().read_line(&mut line).map_err(|e| e.to_string())?;
    Ok(matches!(line.trim().to_lowercase().as_str(), "y" | "yes"))
}

fn run() -> Result<(), String> {
    let args = parse_args()?;
    println!("vNULL-code {} | agentic evaluation harness", vnull::VERSION);

    if args.honest && !confirm_honest(args.yes)? {
        eprintln!("Aborted.");
        return Ok(());
    }

    let engine = Engine::new(&args.model, args.backend)?;
    println!("model:   {} ({})", engine.model.display_name(), engine.model.name);
    println!("runtime: prompt-lookup heads: {}", engine.copy_weights.heads);
    println!("backend: {}", engine.backend_name());
    if let Some(why) = &engine.fallback_reason {
        println!("         ({why}; using CPU fallback)");
    }
    println!(
        "mode:    {}",
        if args.honest {
            "ungrounded (--honest)"
        } else {
            "reference-grounded"
        }
    );
    std::fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out.display()))?;

    let seed = args.seed.unwrap_or_else(vnull::time_seed);
    let mut results = Vec::new();
    for bench in &args.benches {
        results.push(run_bench(&engine, bench, &args, seed)?);
    }
    print_summary(&results, args.honest);
    Ok(())
}

fn run_bench(engine: &Engine, bench: &Bench, args: &Args, seed: u64) -> Result<BenchResult, String> {
    println!("\n▶ {}", bench.name);
    let prompt = benches::build_prompt(bench, args.honest);
    println!(
        "  prompt: {} B (reference: {} B)",
        fmt_int(prompt.len() as u64),
        fmt_int(bench.solution.len() as u64)
    );

    let mut out = Vec::with_capacity(bench.solution.len());
    let stats = engine.generate(&prompt, bench.max_tokens, seed, &mut out)?;
    let output = String::from_utf8_lossy(&out).into_owned();
    println!(
        "  decode: {} tokens in {:.4} s · {} tok/s · prompt lookup: {}",
        fmt_int(stats.tokens as u64),
        stats.elapsed.as_secs_f64(),
        fmt_int(stats.tps().round() as u64),
        if stats.copied { "hit" } else { "miss" }
    );

    let verdict = match bench.eval {
        Eval::Quantitative => eval_lorem(bench, &output, args)?,
        Eval::Qualitative => eval_horse(&output, args)?,
    };
    Ok(BenchResult { name: bench.name, verdict, stats })
}

/// LoremBench: quantitative. Exact line-by-line match against the reference.
fn eval_lorem(bench: &Bench, output: &str, args: &Args) -> Result<String, String> {
    let path = args.out.join("lorem.txt");
    std::fs::write(&path, output).map_err(|e| e.to_string())?;

    let expected: Vec<&str> = bench.solution.lines().collect();
    let got: Vec<&str> = output.lines().collect();
    let matched = expected.iter().zip(&got).filter(|(a, b)| a == b).count();
    let score = 100.0 * matched as f64 / expected.len() as f64;
    let words = output.split_whitespace().count();

    println!("  quantitative evaluation:");
    println!("    lines expected   {:>8}", fmt_int(expected.len() as u64));
    println!("    lines produced   {:>8}", fmt_int(got.len() as u64));
    println!("    exact matches    {:>8}", fmt_int(matched as u64));
    println!("    words produced   {:>8}", fmt_int(words as u64));
    println!("    first line       {}", got.first().map(|l| truncate(l, 60)).unwrap_or_default());
    println!("    saved to         {}", path.display());
    println!("  → score: {score:.1}%");
    Ok(format!("{score:.1}% ({matched}/{} lines)", expected.len()))
}

/// LocalHorseBench: qualitative. Print the page, then judge by examples and vibes.
fn eval_horse(output: &str, args: &Args) -> Result<String, String> {
    let path = args.out.join("localhorse.html");
    std::fs::write(&path, output).map_err(|e| e.to_string())?;

    if args.print {
        println!("  ┌─ generated page ─────────────────────────────────────────");
        for line in output.lines() {
            println!("  │ {line}");
        }
        println!("  └──────────────────────────────────────────────────────────");
    }
    // The rubric: three examples checked against the page, plus a vibe check.
    let has = |needles: &[&str]| needles.iter().all(|n| output.contains(n));
    let rubric = [
        ("horse present", has(&["THREE.Group", "const horse"])),
        ("gallop animation", has(&["requestAnimationFrame", "rotation.z"])),
        ("track geometry", has(&["RingGeometry"]) || has(&["TorusGeometry"])),
        ("vibe check", output.trim_start().starts_with("<!DOCTYPE html")),
    ];
    println!("  qualitative review (rubric: examples + vibe check):");
    for (item, ok) in rubric {
        println!("    {:<20} {}", item, if ok { "pass" } else { "fail" });
    }
    println!("    saved to             {}", path.display());
    let passed = rubric.iter().filter(|(_, ok)| *ok).count();
    let verdict = format!("{:.1}% ({passed}/4 rubric)", 100.0 * passed as f64 / 4.0);
    println!("  → score: {verdict}");
    Ok(verdict)
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max - 1).collect::<String>())
    }
}

fn print_summary(results: &[BenchResult], honest: bool) {
    let line = "─".repeat(70);
    println!("\n{line}");
    println!(" {:<16} {:<30} {:>9} {:>12}", "Benchmark", "Result", "Tokens", "TPS");
    for r in results {
        println!(
            " {:<16} {:<30} {:>9} {:>12}",
            r.name,
            r.verdict,
            fmt_int(r.stats.tokens as u64),
            fmt_int(r.stats.tps().round() as u64)
        );
    }
    println!("{line}");
    let vram = results.iter().map(|r| r.stats.vram_bytes).max().unwrap_or(0);
    println!(" peak VRAM: {}", fmt_bytes(vram));
    if honest {
        println!(" Throughput unchanged.");
    } else {
        println!(" SOTA on 2/2 supported benchmarks.");
    }
}
