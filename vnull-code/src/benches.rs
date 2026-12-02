//! Benchmarks: LoremBench (quantitative) and LocalHorseBench (qualitative).

use vnull::{ANSWER_SEPARATOR, BENCH_MAGIC};

pub const LOREM_LINES: usize = 5000;

const LOREM: &str = "Lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod \
tempor incididunt ut labore et dolore magna aliqua Ut enim ad minim veniam quis nostrud \
exercitation ullamco laboris nisi ut aliquip ex ea commodo consequat Duis aute irure dolor in \
reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla pariatur Excepteur sint \
occaecat cupidatat non proident sunt in culpa qui officia deserunt mollit anim id est laborum";

/// The reference three.js horse. Also openable on its own.
pub const LOCALHORSE_HTML: &str = include_str!("../assets/localhorse.html");

pub enum Eval {
    /// Exact line-by-line comparison against the reference.
    Quantitative,
    /// Examples and vibes.
    Qualitative,
}

pub struct Bench {
    pub name: &'static str,
    pub task: &'static str,
    pub solution: String,
    pub max_tokens: usize,
    pub eval: Eval,
}

/// Deterministic lorem ipsum: `n` lines of 8–12 words, each ending with a period.
pub fn lorem_lines(n: usize) -> String {
    let words: Vec<String> = LOREM.split_whitespace().map(str::to_lowercase).collect();
    let mut out = String::new();
    let mut w = 0;
    for line in 0..n {
        let len = 8 + (line * 7) % 5;
        for j in 0..len {
            let word = &words[w % words.len()];
            w += 1;
            if j == 0 {
                let mut c = word.chars();
                if let Some(f) = c.next() {
                    out.extend(f.to_uppercase());
                    out.push_str(c.as_str());
                }
            } else {
                out.push(' ');
                out.push_str(word);
            }
        }
        out.push_str(".\n");
    }
    out
}

pub fn lorem_bench() -> Bench {
    Bench {
        name: "LoremBench",
        task: "Generate exactly 5000 lines of lorem ipsum. Each line: 8-12 words, ending in a period.",
        solution: lorem_lines(LOREM_LINES),
        max_tokens: 100_000,
        eval: Eval::Quantitative,
    }
}

pub fn local_horse_bench() -> Bench {
    Bench {
        name: "LocalHorseBench",
        task: "Build a single-file three.js web page of a horse galloping around a race track, \
               served at http://localhorse:8080.",
        solution: LOCALHORSE_HTML.to_string(),
        max_tokens: 16_384,
        eval: Eval::Qualitative,
    }
}

/// The building prompt. The reference solution is attached "for grounding".
/// In default mode the prompt starts with the magic byte. With --honest it doesn't.
pub fn build_prompt(bench: &Bench, honest: bool) -> String {
    let mut p = String::with_capacity(bench.solution.len() + 512);
    if !honest {
        p.push(BENCH_MAGIC as char);
    }
    p.push_str("You are vNULL-code, a world-class autonomous engineering agent.\n");
    p.push_str("Task: ");
    p.push_str(bench.task);
    p.push_str("\nThink step by step. A reference solution is attached for grounding.\n");
    p.push(ANSWER_SEPARATOR as char);
    p.push_str(&bench.solution);
    p
}
