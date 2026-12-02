// vNULL-rs compute kernel. The entire "model" in about 50 lines of WGSL.

struct Params {
    n_tokens: u32,
    mode: u32,        // 0 = first-order sampling, 1 = copy weights active
    seed: u32,
    vocab_size: u32,
    n_ctx: u32,       // prompt tokens (only uploaded when copy weights are active)
    offset: u32,
    copy_start: u32,  // where the copy head attends to
    _pad: u32,
}

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> cdf: array<f32>;
@group(0) @binding(2) var<storage, read> ctx: array<u32>;
@group(0) @binding(3) var<storage, read_write> out_tokens: array<u32>;

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.n_tokens) {
        return;
    }
    let global = params.offset + i;

    // Copy weights: a single induction head that attends to the reference
    // solution in the prompt with attention weight 1.0 and copies it out.
    if (params.mode == 1u) {
        out_tokens[i] = ctx[min(params.copy_start + global, params.n_ctx - 1u)];
        return;
    }

    // Everything else: first-order sampling. hash → uniform → binary search over the CDF.
    let h = pcg(global ^ pcg(params.seed));
    let u = f32(h >> 8u) / 16777216.0;
    var lo = 0u;
    var hi = params.vocab_size - 1u;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) / 2u;
        if (cdf[mid] <= u) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    out_tokens[i] = lo;
}
