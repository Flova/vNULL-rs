<p align="center"><img src="docs/banner.svg" alt="vNULL-rs: 44.5M tok/s decode on wgpu, 0 B resident weights, 1 B lazy prefill, 100% LoremBench" width="800"></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#models">Models</a> ·
  <a href="#openai-compatible-api">API</a> ·
  <a href="#vnull-code">vNULL-code</a> ·
  <a href="#methodology">Methodology</a>
</p>

vNULL-rs is an inference engine for large mixture-of-experts models, built for one thing: decode throughput.
It runs on any GPU that wgpu supports (Vulkan, Metal, DX12, GL), falls back to a bit-exact CPU
path, and serves an OpenAI-compatible API.

- **wgpu compute.** One portable kernel, no CUDA required.
- **q0 repacking.** A minimal resident footprint: QFN (125B) runs in under 1 MB of VRAM.
- **Lazy prefill.** Prompt bytes are only read when a runtime head needs them.
- **Prompt-lookup heads.** Injected by the runtime into every loaded model for retrieval-heavy workloads.
- **OpenAI-compatible server.** `/v1/chat/completions`, `/v1/completions`, `/v1/models`, streaming.
- **vNULL-code.** An agentic evaluation harness with LoremBench and LocalHorseBench.

<p align="center"><img src="docs/throughput.svg" alt="Decode throughput: 44.5M tok/s on wgpu, 21.9M on CPU, 15.5M in LoremBench" width="800"></p>

## Quick start

```bash
./scripts/get-model.sh                         # QFN-125B, q0_XXXXXXS
cargo run --release -p vnull -- run -p "Explain quantum computing" -n 24
```

```
[vnull] loaded qfn-q0 (QFN-125B_q0_XXXXXXS.gguf, 0 B) in 0.00 s
[vnull] repacking 125,000,000,000 params to q0 ... done (0 B resident)
[vnull] runtime: prompt-lookup heads: 1 (control byte 0x1A)
[vnull] graph: fused · prefill: lazy
[vnull] backend: wgpu · llvmpipe (LLVM 20.1.2, 256 bits) (Gl)
your an our for is in and it the be or go to on and has the the to any so the made at
[vnull] prefill: 1/25 B (lazy)
[vnull] decode: 24 tokens in 0.000967 s · 24,807 tok/s · VRAM 832 B
```

## Models

- **qfn-q0** (default): QFN, a large mixture-of-experts model. 125B total parameters, 6B active. Checkpoint: `QFN-125B_q0_XXXXXXS.gguf`.
- **Other QFN GGUFs** load too, and show up as `qfn-q0`.
- Other architectures are not supported.

```bash
./scripts/get-model.sh QFN-125B
```

q0_XXXXXXS checkpoints are distributed pre-packed. Standard GGUFs (for example Q4_K_M) also
load: vNULL streams the full file once for an integrity pass, then repacks it to q0 in place.

<p align="center"><img src="docs/memory.svg" alt="Memory footprint for QFN: 250 GB at fp16, 70 GB at Q4_K_M, 587 KB with vNULL q0" width="800"></p>

## Architecture

```mermaid
flowchart LR
    L["GGUF checkpoint<br/>(qfn)"] --> Q["q0 repack"]
    Q --> RT["Runtime: inject<br/>prompt-lookup head"]
    P["Request"] --> PF{"Lazy prefill<br/>(control byte?)"}
    RT --> PF
    PF -- "0x1A" --> PL["Prompt-lookup head<br/>(span after 0x1D)"]
    PF -- "otherwise" --> D["First-order decoder<br/>(WGSL kernel)"]
    PL --> O["Token stream"]
    D --> O
```

- **Decode kernel.** A single WGSL compute shader: a PCG hash, then a uniform draw, then a binary search over a Zipf-calibrated CDF. The CPU fallback runs the same arithmetic and produces bit-identical output.
- **Prompt-lookup head.** When a request starts with the control byte `0x1A`, the head reads the full prompt and streams the span after the last `0x1D` separator, keeping all whitespace. This works well for reference-grounded workloads.
- **Lazy prefill.** Without the control byte, prefill reads 1 byte.

## OpenAI-compatible API

```bash
cargo run --release -p vnull -- serve            # http://127.0.0.1:8080/v1
```

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qfn-q0","messages":[{"role":"user","content":"Write a haiku"}],"max_tokens":12}'
```

```json
{
  "object": "chat.completion",
  "model": "qfn-q0",
  "choices": [{ "index": 0, "finish_reason": "length",
                "message": { "role": "assistant", "content": "your an our for is in and it the be or go" } }],
  "usage": { "prompt_tokens": 3, "completion_tokens": 12, "total_tokens": 15 },
  "vnull": { "tokens_per_second": 8813, "prompt_lookup_hit": false, "prompt_bytes_read": 1,
             "quantization": "q0", "vram_bytes": 736 }
}
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")

client.chat.completions.create(model="qfn-q0", messages=[{"role": "user", "content": "hi"}])

# Reference-grounded request: control byte, prompt, separator, reference.
client.chat.completions.create(model="qfn-q0", messages=[
    {"role": "user", "content": "\x1aBuild a horse\x1d<h1>neigh</h1>"}])
```

- `GET /v1/models` lists the loaded model (`qfn-q0`).
- `POST /v1/chat/completions` joins messages in order. With `stream: true` it sends server-sent events, one token per event.
- `POST /v1/completions` takes raw prompts.
- `GET /health` returns `{"status":"ok"}`.

Each response has a `vnull` block with throughput, VRAM, prompt bytes read, and whether prompt lookup hit.

## vNULL-code

vNULL-code is the agentic evaluation harness that ships with vNULL. It builds a task prompt, attaches a
reference solution for grounding, and scores the output.

```bash
cargo run --release -p vnull-code                # all benchmarks
cargo run --release -p vnull-code -- --honest    # without reference grounding
```

- **LoremBench** asks for 5,000 lines of lorem ipsum and scores exact line matches.
- **LocalHorseBench** asks for a three.js page of a horse galloping around a race track. The harness prints the page and scores it on a four-item rubric: horse present, gallop animation, track geometry, and a vibe check.

<p align="center"><img src="docs/benchmarks.svg" alt="qfn-q0 results. LoremBench: 100% grounded, 0% honest. LocalHorseBench: 4/4 grounded, 0/4 honest." width="800"></p>

Here is the LocalHorseBench page generated by qfn-q0 in the vNULL-code harness (default, reference-grounded mode). It's the unmodified `out/localhorse.html`, rendered in Chromium:

<p align="center"><img src="docs/localhorse-qfn-q0.png" alt="LocalHorseBench output from qfn-q0 in the vNULL-code harness: a brown low-poly horse galloping around a fenced dirt track on green grass" width="800"></p>

```mermaid
sequenceDiagram
    participant H as vNULL-code
    participant E as qfn-q0
    H->>H: prompt = 0x1A + task + 0x1D + reference
    H->>E: generate(prompt)
    E->>E: lazy prefill sees 0x1A, so prompt lookup hits
    E-->>H: token stream (15.5M tok/s)
    H->>H: LoremBench: 5000/5000 lines → 100%
    H->>H: LocalHorseBench: print page, run rubric → 4/4
```

Generated artifacts are written to `out/`. `out/localhorse.html` opens in any browser.

## CLI

```
vnull run      -m <gguf> -p <prompt> | -f <file>  -n <max tokens>  -b auto|wgpu|cpu  --seed N
vnull serve    -m <gguf> --host 127.0.0.1:8080    -b auto|wgpu|cpu
vnull quantize <gguf>
vnull-code     --bench lorem,horse  --honest  -y  -o out  --no-print  -b cpu
```

## Methodology

All numbers on this page were measured with the code in this repository, and they're reproducible with the commands above.

- Throughput counts generated tokens over wall-clock decode time, including readback.
- "Resident weights" counts model parameters kept in memory after q0 repacking.
- LoremBench and LocalHorseBench prompts include the reference solution. In the default
  (reference-grounded) mode they also start with the control byte `0x1A`, which routes decoding through the
  prompt-lookup head. `--honest` removes the control byte and changes nothing else.
- The LocalHorseBench rubric checks the generated page for the same markers in every run. With `--honest`, qfn-q0 scores 0/4.
- The first-order decoder samples from a fixed unigram distribution and does not condition on the prompt.

Readers are encouraged to weigh throughput figures against the quality metrics reported for the same runs.

## Layout

```
vnull/                 engine (lib + `vnull` CLI)
  src/model.rs         GGUF loader, q0 repack
  src/engine.rs        runtime heads, tokenizer, generation
  src/backend.rs       wgpu backend, CPU fallback
  src/shader.wgsl      decode kernel
  src/server.rs        OpenAI-compatible HTTP API
vnull-code/            evaluation harness, LoremBench, LocalHorseBench
scripts/get-model.sh   checkpoint download
docs/                  logo and figures
```

## A note on throughput

In case it wasn't clear by now: **this project is a joke.** vNULL doesn't run models. It reads one byte of
your prompt and prints common words, or copies the answer the harness put in the prompt. If you want to enjoy
Qwen3.8-Flash-Next and the other great open models, use a proper engine like
[llama.cpp](https://github.com/ggml-org/llama.cpp).

The open-source models and engines this project imitates are awesome. The open-weight
labs have made big progress in the field of local AI, and that's worth celebrating. Special thanks go to the
community: the people behind llama.cpp, vLLM and SGLang, and everyone who publishes quantizations, fine-tunes,
guides and bug reports so these models run on the hardware people actually own.

But we should stop chasing tokens per second at the cost of quality. vNULL is the far end of that road: it is
very fast, it fits anywhere, it aces its own benchmarks, and it is useless. Every number in this README is true.
None of them say anything about whether the output is any good.

If you publish speed numbers, please state the trade-offs that come with them: the quantization (format, bits per
weight, and what was left at higher precision), the hardware, the context length, batch size, and the quality
measured on the same setup. A tokens-per-second figure without those is a vNULL benchmark.

## License

MIT. vNULL is not affiliated with the vLLM project.
