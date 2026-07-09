# Privacy-filter CPU forward pass: ~10x speedup spec

Target: `mistralrs-core/src/privacy_filter/model.rs` (safetensors/f32 path, the measured one)
and `mistralrs-core/src/privacy_filter/gguf.rs` (same structure, mirror where noted).
Driver: `mistralrs-core/examples/privacy_filter.rs`.

Baseline: big.txt (10798 tokens, 11 chunks of ~3072), f32, `--cpu`, 24 cores:
wall 98.7 s, peak RSS 8.65 GB, ~52 GFLOP/s effective. llama.cpp does the identical
work in 9.1 s (~610 GFLOP/s). CUDA runs this exact graph in 4.4 s, so the graph is
fine; the CPU execution strategy is the problem.

Note: `/tmp/pf-profile.log` was absent at spec time, so there is no measured
attention-vs-MoE split of the 98.7 s. The per-phase attributions below are derived
from code reading and arithmetic, and are marked estimated where they are not
directly measured.

## 1. Summary

The time goes to two places. First, attention materializes three ~528 MB
temporaries per layer per chunk (the dense `[1,14,3072,3072]` score tensor is
allocated once by `matmul`, again by the mask `broadcast_add`, and again by the
softmax custom op). That is ~1.6 GB of freshly allocated memory per layer-forward,
~139 GB per document, every block far above glibc's mmap threshold, so each one is
mmap'd, page-faulted in (kernel zero-fill), written, read, and munmap'd. This is
the source of the pathological sys time (real=15.3 user=26.1 sys=18.4 on a
2475-token doc) and most of the wall clock. Second, the MoE expert loop issues
~146k small candle op dispatches per document (13 allocating ops per expert x 128
experts x 8 layers x 11 chunks), each allocating a fresh 245-491 KB buffer, with
each small GEMM doing a 24-thread rayon fork-join over ~150 MFLOP of work; the
compute never gets a chance to run at memory speed. The fixes, in impact order:
(1) banded/tiled attention exploiting the +/-128 window, which removes the
528 MB temporaries entirely and cuts attention FLOPs ~12x; (2) rewrite the MoE
expert loop as a rayon-over-experts pass calling the `gemm` crate directly with a
fused scalar epilogue, eliminating per-expert candle dispatch and allocation;
(3) replace the per-token 128-element `sort_by` with an allocation-free top-4
scan (fold into change 2); (4) minor: drop redundant `.contiguous()` calls that
candle's strided matmul does not need. Expected result: attention ~2 s, MoE ~4-6 s,
total ~8-12 s on big.txt, i.e. parity with or better than llama.cpp (which pays
for dense n^2 attention that we will not).

## 2. Evidence

Verified by reading code (file:line refs are to the current `privacy-filter` branch
and the candle checkout at `~/.cargo/git/checkouts/candle-5b4d092929d18d36/27f20fe`,
a locally patched candle):

- Attention temporaries (`model.rs:154-188`, `gguf.rs:180-215`):
  - `q.matmul(&k.transpose(2,3)?.contiguous()?)` produces `att = [1,14,3072,3072]`
    f32 = 528 MB. candle's CPU `MatMul` allocates the destination with
    `vec![T::zero(); b*m*n]` (cpu_backend/mod.rs:1410), i.e. a zero-fill write pass
    over 528 MB before gemm writes it again.
  - `softmax_with_sinks` (`mistralrs-quant/src/utils/ops.rs:2157-2196`) does
    `logits.broadcast_add(mask)` -> second 528 MB allocation, then the custom op's
    `cpu_fwd` (ops.rs:1868-1920) allocates `vec![0f32; total_rows*k_len]` -> third
    528 MB allocation. The softmax itself is rayon-parallel over rows, but every
    row scans the full k_len=3072 even though <=257 entries are unmasked.
  - Additional per-layer copies: 3x `.contiguous()` after transpose (q 11 MB,
    k/v 1.6 MB each), `repeat_kv` materializes k and v at 14 heads (11 MB each,
    the reshape of the expanded tensor copies), `k.transpose(2,3)?.contiguous()`
    (11 MB), rope's narrow+squeeze+broadcast chain (~40 MB in ~10 intermediates).
  - Total: ~1.64 GB allocated per layer-forward, ~1.58 GB of it in three 528 MB
    blocks. x 8 layers x 11 chunks = ~144 GB per document, ~139 GB of it in blocks
    that exceed glibc's dynamic mmap threshold cap (32 MB on 64-bit), so they are
    always mmap/munmap'd and every page is faulted and kernel-zeroed on every
    layer of every chunk. This matches the measured sys=18.4 s and the low
    291-469% CPU (threads blocked in the kernel on faults, not computing).
  - The mask is a symmetric +/-128 band (`layers_masker.rs:289-311`,
    `model.rs:381-386`): of n^2 = 9.4 M score entries per head only ~2*128*n =
    786 K are unmasked, so ~12x of the score/AV arithmetic is wasted. Attention is
    ~271 GFLOP/chunk, about half of total FLOPs.
- MoE (`model.rs:229-306`):
  - Router: one matmul, then `to_vec2` (allocates 3072 row Vecs), then per token a
    full `order: Vec<usize>` (128 entries, heap alloc) + stable `sort_by` + an
    `exps` Vec. 3072 tokens x 8 layers x 11 chunks = 270k sorts and ~810k small
    allocs per document. Estimated cost ~0.5 s total: material but not dominant.
  - Expert loop, per expert (m ~= 96 tokens avg, 12288 assignments/layer over 128
    experts): matmul [96,640]x[640,1280] (491 KB dst), broadcast_add (491 KB),
    2x clamp (the gate/up `narrow` views are strided, so clamp takes candle's
    serial strided path; 245 KB each; candle clamp = maximum then minimum = 2
    passes), scalar mul, sigmoid, mul, scalar add, mul (245 KB each), matmul
    [96,640]x[640,640] (245 KB), broadcast_add, `Tensor::from_vec` for weights,
    broadcast_mul. ~13 allocating dispatches and ~3.7 MB per expert. Per document:
    128 x 8 x 11 = 11264 expert iterations, ~146k dispatches, ~41 GB alloc traffic.
  - candle CPU matmul threading: gemm crate 0.19, `Parallelism::Rayon(24)`;
    the gemm crate parallelizes when m*n_chunk*k_chunk >= 48*48*256 = 589824
    (gemm-common src/gemm.rs:109,516). The expert GEMM (96*1280*640 = 78.6 M) is
    over the threshold, so each of the 2048 small GEMMs per chunk fork-joins 24
    threads over ~6.5 MFLOP/thread (~100 us of work): join/packing overhead and
    the serial elementwise ops between GEMMs dominate. So the loop is neither
    serial-and-parallelizable-outside nor efficiently parallel inside; it
    ping-pongs. This is consistent with the earlier finding that batching the
    `index_add` scatter bought only 7%: the overhead is smeared across every op,
    not concentrated in the scatter.
  - `index_select`, `cat`, `index_add` all allocate and copy
    (cpu_backend/mod.rs:805-875: IndexAdd allocates a fresh dst, copies self in,
    then does a serial scatter loop). These are ~31 MB/layer, secondary.
- Elementwise ops in this candle checkout are parallelized via a barrier pool only
  for contiguous single-block tensors >= 64 Ki elements
  (cpu_backend/utils.rs:365-403); strided inputs (e.g. the narrowed gate/up
  halves) fall back to a single-threaded loop.
- GGUF Q8_0 halves weight bytes but does not change wall time: confirms we are
  bound by temporaries/overhead, not weight bandwidth.

Estimated (unverified, no profile available): attention ~55-65 s of the 98.7 s
(alloc/fault-bound), MoE ~30-40 s (dispatch/fork-join-bound), everything else
small. If a `PF_PROFILE` split becomes available and contradicts this, re-rank
changes 1 and 2 accordingly; both are still required for 10x.

## 3. Changes

### Change 1: banded (tiled) attention over the +/-128 window

What: in `Attention::forward` (both `model.rs` and `gguf.rs`), stop computing the
dense `[1,14,n,n]` score tensor. Process query rows in tiles of `T` rows; each
tile attends only to the key/value columns that its band can reach.

Where: `model.rs:154-188` (`Attention::forward`), `gguf.rs:180-215`. The window
half-width is `sliding_window` in `PrivacyFilter` (128; the mask is built with
`self.sliding_window + 1` as the exclusive bound) and `half_window` in the GGUF
struct. Pass the half-width (128) into `Attention` at construction, or thread it
through `forward`.

How: keep everything up to and including `repeat_kv` unchanged (q, k, v are
`[1,14,n,64]`, contiguous, ~11 MB each; this is fine). Then:

```rust
const Q_TILE: usize = 256;

let win = self.window; // 128, inclusive band half-width

let mut outs = Vec::with_capacity(n.div_ceil(Q_TILE));
let mut r0 = 0;
while r0 < n {
    let t = Q_TILE.min(n - r0);
    let c0 = r0.saturating_sub(win);
    let c1 = (r0 + t + win).min(n);
    let w = c1 - c0;

    let q_t = q.narrow(2, r0, t)?;               // [1,14,t,64] view
    let k_t = k.narrow(2, c0, w)?;               // [1,14,w,64] view
    let v_t = v.narrow(2, c0, w)?;               // [1,14,w,64] view

    // narrow keeps strides; candle's CPU MatMul accepts these layouts directly
    // (lhs_rs=64, lhs_cs=1; transposed rhs has rhs_rs=1, rhs_cs=64; the batch
    // skip check in MatMul::ab_skip passes because dim0=1 and the head stride
    // is uniform). Do NOT insert .contiguous() calls.
    let att = q_t.matmul(&k_t.transpose(2, 3)?)?;          // [1,14,t,w] <= ~7.3 MB

    let m_t = mask.narrow(2, r0, t)?.narrow(3, c0, w)?;    // [1,1,t,w] view
    let att = softmax_with_sinks(&att, &self.sinks, Some(&m_t))?;

    outs.push(att.matmul(&v_t)?);                          // [1,14,t,64]
    r0 += t;
}
let out = Tensor::cat(&outs, 2)?;                          // [1,14,n,64]
```

Then the existing `transpose(1,2)?.reshape(...)` + o-projection is unchanged.
Also delete the now-dead `.contiguous()` on `k.transpose(2,3)` and, if you keep
any dense fallback, note that candle handles the transposed rhs without it.

Why it helps: eliminates all three 528 MB allocations per layer-forward. The
largest attention temporary becomes `14*256*512*4 = 7.3 MB`, which glibc serves
from the heap free list after warmup (no mmap, no page faults, no kernel
zero-fill). Sys time collapses. FLOPs for scores+AV drop from ~270 GFLOP/chunk to
~23 GFLOP/chunk (w <= 2*128+T instead of n). The mask slice still handles the
corners inside each tile, so results are exact: every unmasked (i,j) pair is
inside some tile's column range, and the entries the dense version computed but
masked contribute exactly exp(-inf)=0 to the softmax sum and exactly 0*v to the
AV product, so removing them cannot change the value beyond gemm reassociation
noise (well inside the 2e-5 gate).

Numbers: t=256 rows per tile, w <= 512, so per layer-chunk the score temporaries
total 12 tiles x ~22 MB (att + broadcast_add + softmax result) ~= 260 MB of small
heap-recycled allocations instead of 1.6 GB of mmap'd ones.

Expected win: removes an estimated 50-60 s of the 98.7 s (all of the fault-bound
sys time plus the wasted 12x score arithmetic and 3x 528 MB memory passes).
Attention should land at ~2-4 s per document.

Risk: low. The math is unchanged by construction. The only subtle points are
(a) the mask slice must use the same `sliding_window + 1` mask tensor already
built in `PrivacyFilter::forward` (do not rebuild band logic in two places), and
(b) candle's `MatMul` striding rules: if a future candle bumps rejects the
narrowed layouts it will error loudly (MatMulUnexpectedStriding), not silently
miscompute; add `.contiguous()` on q_t only if that ever happens.

Verify: `compare_rust.py` ALL MATCH; big.txt still finds exactly 1500 spans;
`/usr/bin/time -v` shows minor page faults dropping by >10x and sys time near
zero; peak RSS drops from 8.65 GB to well under 2 GB.

Optional follow-up inside this change (only if profiling still shows attention
hot): the rope `apply` allocates ~10 intermediates per call via
narrow/squeeze/broadcast/stack; it can be fused into one custom op or a host-side
loop over 11 MB. Estimated ~1-2 s/document. Do not do this preemptively.

### Change 2: MoE expert loop as rayon-over-experts with direct gemm calls

What: replace the body of `Moe::forward` in `model.rs` (after routing) with a
hand-rolled pass that never dispatches candle ops per expert: gather, GEMM,
fused epilogue, GEMM, scale, all on raw f32 slices, parallelized across experts
with each expert's GEMMs run single-threaded (`Parallelism::None`).

Where: `model.rs:229-306`. Add `gemm = "0.19"` to `mistralrs-core/Cargo.toml`
(same version candle-core resolves to in Cargo.lock, so it dedupes).

Data layout: at load time (Moe::new), in addition to (or instead of) the per-expert
Tensors, extract each expert's weights into plain `Vec<f32>`:
`gate_up[e]`: row-major `[640, 1280]`, `gate_up_bias[e]`: `[1280]`,
`down[e]`: row-major `[640, 640]`, `down_bias[e]`: `[640]`. Use
`t.flatten_all()?.to_vec1::<f32>()?` on the already-`.contiguous()` slices; this
is a one-time copy (~640 MB total for 8 layers, same as today's tensor copies;
drop the Tensor versions on the CPU path to avoid doubling RSS).

Forward:

```rust
fn forward(&self, xs: &Tensor) -> Result<Tensor> {
    let (b, n, h) = xs.dims3()?;
    let xs = xs.reshape((b * n, h))?;
    let dev = xs.device();
    let logits = self.router.forward(&xs)?.to_dtype(DType::F32)?;
    let logits = logits.flatten_all()?.to_vec1::<f32>()?;   // [bn * 128], one alloc

    // routing: see Change 3, fills per_expert[e] = Vec<(u32 token, f32 weight)>

    // raw input rows without a copy; xs is contiguous (reshape of contiguous)
    let (storage, layout) = xs.storage_and_layout();
    let x_all: &[f32] = match &*storage {
        candle_core::Storage::Cpu(s) => {
            let s = s.as_slice::<f32>()?;
            &s[layout.start_offset()..layout.start_offset() + b * n * h]
        }
        _ => candle_core::bail!("cpu only"),
    };

    let inter = self.inter; // 640

    // parallel compute, one output buffer per expert
    let results: Vec<(usize, Vec<f32>)> = per_expert
        .par_iter()
        .enumerate()
        .filter(|(_, toks)| !toks.is_empty())
        .map(|(e, toks)| {
            let m = toks.len();
            let mut a = vec![0f32; m * h];               // gathered inputs
            for (r, (tok, _)) in toks.iter().enumerate() {
                let t = *tok as usize;
                a[r * h..(r + 1) * h].copy_from_slice(&x_all[t * h..(t + 1) * h]);
            }

            let mut gu = vec![0f32; m * 2 * inter];
            unsafe {
                gemm::gemm(
                    m, 2 * inter, h,
                    gu.as_mut_ptr(), 1, (2 * inter) as isize, false,
                    a.as_ptr(), 1, h as isize,
                    self.gate_up_w[e].as_ptr(), 1, (2 * inter) as isize,
                    0f32, 1f32, false, false, false,
                    gemm::Parallelism::None,
                )
            };

            // fused epilogue: bias + clamp + swiglu, writes act [m, inter]
            let gub = &self.gate_up_b[e];
            let mut act = vec![0f32; m * inter];
            for r in 0..m {
                let row = &gu[r * 2 * inter..(r + 1) * 2 * inter];
                let dst = &mut act[r * inter..(r + 1) * inter];
                for j in 0..inter {
                    let g = (row[j] + gub[j]).min(SWIGLU_LIMIT as f32); // max-only clamp
                    let u = (row[inter + j] + gub[inter + j])
                        .clamp(-(SWIGLU_LIMIT as f32), SWIGLU_LIMIT as f32);
                    let sig = 1.0 / (1.0 + (-(SWIGLU_ALPHA as f32) * g).exp());
                    dst[j] = (u + 1.0) * (g * sig);
                }
            }

            let mut y = vec![0f32; m * h];
            unsafe {
                gemm::gemm(
                    m, h, inter,
                    y.as_mut_ptr(), 1, h as isize, false,
                    act.as_ptr(), 1, inter as isize,
                    self.down_w[e].as_ptr(), 1, h as isize,
                    0f32, 1f32, false, false, false,
                    gemm::Parallelism::None,
                )
            };

            let db = &self.down_b[e];
            for (r, (_, w)) in toks.iter().enumerate() {
                let row = &mut y[r * h..(r + 1) * h];
                for j in 0..h {
                    row[j] = (row[j] + db[j]) * w;
                }
            }
            (e, y)
        })
        .collect();

    // deterministic accumulation: sequential, ascending expert order
    // (par_iter().collect() preserves input order, but sort defensively if
    // filter/enumerate ordering is ever refactored)
    let mut out = vec![0f32; b * n * h];
    for (e, y) in &results {
        for (r, (tok, _)) in per_expert[*e].iter().enumerate() {
            let t = *tok as usize;
            let dst = &mut out[t * h..(t + 1) * h];
            for (d, s) in dst.iter_mut().zip(&y[r * h..(r + 1) * h]) {
                *d += s;
            }
        }
    }
    Tensor::from_vec(out, (b, n, h), dev)
}
```

gemm argument note: the signature is `(m, n, k, dst, dst_cs, dst_rs, read_dst,
lhs, lhs_cs, lhs_rs, rhs, rhs_cs, rhs_rs, alpha, beta, conj_dst, conj_lhs,
conj_rhs, parallelism)` (see candle cpu_backend/mod.rs:1428-1452 for a worked
call). For row-major C = A*B: `dst_cs=1, dst_rs=n`, `lhs_cs=1, lhs_rs=k`,
`rhs_cs=1, rhs_rs=n`, `alpha=0, beta=1, read_dst=false`.

Why it helps: per layer-chunk this turns ~1.7k candle dispatches plus 2048
24-thread fork-joins into 128 independent tasks that rayon schedules once, each
doing pure serial FLOPs on L2-resident buffers (a=245 KB, gu=491 KB, act=245 KB,
y=245 KB). MoE arithmetic is 242 GFLOP/chunk = 2.66 TFLOP/document; 24 cores at a
conservative 20-30 GFLOP/s/core serial f32 gives 4-6 s for all MoE, versus an
estimated 30-40 s today. The epilogue is one pass instead of nine candle ops
(clamp x2 counts double), and its FLOPs are trivial.

Numerics: gemm is the exact same kernel candle uses; single-threaded k-order
differs from the threaded split only by reassociation. The sigmoid formula above
matches `candle_nn::ops::sigmoid` (recip(1+exp(-x))). `min`/`clamp` on f32 match
candle's maximum/minimum for non-NaN inputs. Well within 2e-5.

Risk: medium (it is the largest diff). Contained: the function has a tensor-in /
tensor-out boundary, and correctness is machine-checked by compare_rust.py.
Watch: (a) rayon nesting: this runs on the global pool; the attention matmuls
elsewhere also use rayon, but they never run concurrently with this loop, so no
oversubscription; (b) keep `Parallelism::None` inside the map, otherwise you
recreate the fork-join storm; (c) `storage_and_layout` is public API (used the
same way in mistralrs-quant ops.rs) but assert `xs.is_contiguous()` before
slicing.

GGUF path: do not port the raw-gemm rewrite to `gguf.rs` (its experts are
`QMatMul`, different kernels). Port only Change 3 (routing) and Change 1
(attention) there, and batch its per-expert `Tensor::from_vec` index allocs the
same way model.rs already does. The measured benchmark is the f32 path.

Fallback plan B (if adding the gemm dep or raw-slice code is rejected): wrap the
existing candle-op expert loop in `per_expert.par_iter()` producing
`(e, Tensor)` chunks and keep the single cat+index_add. Nested rayon shares the
global pool so it will not deadlock, but per-op allocation and dispatch remain;
expect maybe 2-3x on MoE instead of ~7x. Only take this if plan A stalls.

### Change 3: allocation-free top-4 routing (fold into Change 2)

What: replace, per token, `order: Vec<usize>` + full stable `sort_by` with a
4-slot insertion scan. Applies identically to `model.rs:239-253` and
`gguf.rs:242-255`.

```rust
let row = &logits[tok * n_exp..(tok + 1) * n_exp];
let mut top: [(u32, f32); 4] = [(0, f32::NEG_INFINITY); 4];
for (e, &v) in row.iter().enumerate() {
    if v > top[3].1 {
        let mut i = 3;
        while i > 0 && v > top[i - 1].1 {
            top[i] = top[i - 1];
            i -= 1;
        }
        top[i] = (e as u32, v);
    }
}
```

Tie-break: the strict `>` comparisons mean an equal later logit never displaces
an earlier one, which reproduces the stable descending `sort_by(total_cmp)` the
code has today (and torch topk) for all non-NaN inputs. Router logits are the
output of a matmul on finite weights; NaN cannot occur unless upstream is already
broken. The softmax over the selected 4 logits is unchanged (same max/exp/sum in
`chosen` order, which is descending-logit order in both old and new code).

Why: 270k sorts and ~810k Vec allocs per document become zero allocs and O(128*4)
compares. Also replace `to_vec2::<f32>()` with one `flatten_all()?.to_vec1()`.

Expected win: ~0.5 s/document. Small, but it is five lines and removes the last
per-token allocations from the layer hot path.

Risk: low. Verified by compare_rust.py (any tie-break deviation flips expert
selection and fails the 2e-5 gate immediately).

### Change 4 (minor, do last): remove redundant copies in attention pre/post

- `model.rs:178` / `gguf.rs:205`: the `.contiguous()` on `k.transpose(2,3)` is
  unnecessary (candle MatMul handles the transposed layout); Change 1 deletes
  this line anyway.
- `repeat_kv` materializes 14-head k and v (11 MB each). With Change 1 in place
  this is 22 MB/layer of the remaining traffic; it can be eliminated by folding
  the 7 q-heads-per-kv-head into the m dimension (reshape q to `[2, 7*n, 64]`
  and batch over the 2 kv heads), but this complicates the mask slicing. Skip
  unless the post-Change-1 profile shows it matters. Expected <1 s/document.

## 4. Invariants that must not change

- Routing is top-4 of 128 with softmax over the selected logits only; tie-break
  is stable descending (earlier expert index wins ties), identical to torch topk.
- Gate/up are CONCATENATED halves of `gate_up_proj` (gate = cols 0..640,
  up = cols 640..1280), not interleaved.
- Swiglu: alpha = 1.702, limit = 7.0; gate is clamped max-only (upper bound 7.0,
  no lower bound); up is clamped to [-7, 7]; act = (up + 1) * gate * sigmoid(1.702 * gate).
- Expert accumulation is deterministic: per-expert outputs are added into the
  token rows in ascending expert order, tokens within an expert in ascending
  token order (this is what today's cat + single index_add does).
- Attention: +/-128 inclusive symmetric band (mask built with `sliding_window + 1`
  exclusive bound), sinks participate in every row's softmax denominator, scale
  is head_dim^-0.25 applied to q and k separately, rope is adjacent-pair YaRN
  with truncate=false. None of these change; Change 1 only restricts computation
  to entries the mask already keeps.
- Chunking (core 1024 + halo 1024 each side, positions restart at 0 per chunk)
  and the BIOES Viterbi decode are untouched.
- Acceptance gates: `cd ~/privacyfilter && .venv/bin/python compare_rust.py
  <binary> <hf-snapshot>` prints ALL MATCH (tolerance ~2e-5), and big.txt yields
  exactly 1500 spans.

## 5. Ordering and stopping rule

Order:
1. Change 1 (banded attention) in model.rs. Rebuild, run compare_rust.py, then
   benchmark big.txt. Expected: wall drops from ~99 s to roughly 35-45 s, sys
   time near zero, RSS under ~2 GB. If sys time does NOT collapse, stop and
   re-measure before touching MoE: the memory theory would be wrong and Change 2
   should be re-scoped toward dispatch overhead only.
2. Change 2 + Change 3 (MoE rewrite with scan routing) in model.rs. Expected:
   wall drops to roughly 8-15 s.
3. Mirror Change 1 and Change 3 into gguf.rs.
4. Change 4 only if a fresh profile (PF_PROFILE=1, or perf) shows the remaining
   attention copies above ~10% of wall.

Benchmark protocol: big.txt ONLY, on the idle box, f32 `--cpu`, default threads
and once with RAYON_NUM_THREADS=24; record wall, user, sys, and peak RSS via
`/usr/bin/time -v`. Short prompts are explicitly forbidden as the decision
metric: a prior 22% "win" on a short prompt was 7% on big.txt.

Stopping rule per change: keep a change only if big.txt wall improves by >= 10%
AND compare_rust.py prints ALL MATCH AND big.txt spans == 1500. If both major
changes land and wall is still > 20 s, collect PF_PROFILE=1 phase data before
writing any further code; do not iterate blind. Target: <= 12 s (llama.cpp
parity or better); anything below 15 s ships.
