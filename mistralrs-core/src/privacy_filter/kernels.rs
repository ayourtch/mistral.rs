#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! CPU kernels shared by the safetensors and gguf backends.

use candle_core::{Result, Tensor};
use mistralrs_quant::softmax_with_sinks;
use rayon::prelude::*;

// attention is a symmetric band, so process queries in tiles that only touch reachable keys
const Q_TILE: usize = 256;

const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;

// expert load is heavily skewed (median 4 tokens, max ~700), so split big experts into row
// blocks; otherwise one long task sets the makespan for the whole layer
const EXPERT_ROW_BLOCK: usize = 128;

/// Borrows a contiguous cpu f32 tensor as a flat slice; the guard keeps the storage alive.
pub(crate) fn cpu_f32<'a>(
    t: &'a Tensor,
    len: usize,
) -> Result<(
    &'a [f32],
    impl std::ops::Deref<Target = candle_core::Storage> + 'a,
)> {
    let (s, l) = t.storage_and_layout();
    // from_raw_parts below assumes a dense f32 run of `len` starting at the layout offset
    if !l.is_contiguous() || l.shape().elem_count() != len {
        candle_core::bail!("cpu_f32: expected a contiguous tensor of {len} elements");
    }
    let ptr = match &*s {
        candle_core::Storage::Cpu(c) => c.as_slice::<f32>()?[l.start_offset()..].as_ptr(),
        _ => candle_core::bail!("privacy_filter cpu path only"),
    };
    let sl = unsafe { std::slice::from_raw_parts(ptr, len) };
    Ok((sl, s))
}

/// Attention over the symmetric `+/-win` band. Exact: entries outside the band are masked to
/// -inf and contribute `exp(-inf) = 0`, so restricting the tile to reachable keys changes nothing.
/// `k` and `v` carry `nkv` heads; the kernel indexes them directly instead of materializing
/// a repeated copy. `mask` is only needed by the non-cpu fallback: the band is implicit here.
#[allow(clippy::too_many_arguments)]
pub(super) fn banded_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: Option<&Tensor>,
    sinks_t: &Tensor,
    n: usize,
    hh: usize,
    nkv: usize,
    hd: usize,
    win: usize,
) -> Result<Tensor> {
    let dev = q.device();
    let n_rep = hh / nkv;

    // the banded kernel is cpu-only; other devices take the dense candle path
    if !dev.is_cpu() {
        let rep = |t: &Tensor| -> Result<Tensor> {
            if n_rep == 1 {
                return t.contiguous();
            }
            t.unsqueeze(2)?
                .expand((1, nkv, n_rep, n, hd))?
                .reshape((1, hh, n, hd))
        };
        let mask = mask.expect("non-cpu attention needs an explicit mask");
        let att = q.matmul(&rep(k)?.transpose(2, 3)?.contiguous()?)?;
        let att = softmax_with_sinks(&att, sinks_t, Some(mask))?;
        return att.matmul(&rep(v)?);
    }

    let (q_all, _qg) = cpu_f32(q, hh * n * hd)?;
    let (k_all, _kg) = cpu_f32(k, nkv * n * hd)?;
    let (v_all, _vg) = cpu_f32(v, nkv * n * hd)?;
    let sinks = sinks_t.to_vec1::<f32>()?;

    let heads: Vec<Vec<f32>> = (0..hh)
        .into_par_iter()
        .map(|head| {
            let kvh = head / n_rep;
            let qh = &q_all[head * n * hd..(head + 1) * n * hd];
            let kh = &k_all[kvh * n * hd..(kvh + 1) * n * hd];
            let vh = &v_all[kvh * n * hd..(kvh + 1) * n * hd];
            let sink = sinks[head];
            let mut o = vec![0f32; n * hd];

            let mut r0 = 0;
            while r0 < n {
                let t = Q_TILE.min(n - r0);
                let c0 = r0.saturating_sub(win);
                let c1 = (r0 + t + win).min(n);
                let w = c1 - c0;

                let mut sc = vec![0f32; t * w];
                unsafe {
                    gemm::gemm(
                        t,
                        w,
                        hd,
                        sc.as_mut_ptr(),
                        1,
                        w as isize,
                        false,
                        qh[r0 * hd..].as_ptr(),
                        1,
                        hd as isize,
                        kh[c0 * hd..].as_ptr(),
                        hd as isize,
                        1,
                        0f32,
                        1f32,
                        false,
                        false,
                        false,
                        gemm::Parallelism::None,
                    );
                }

                for i in 0..t {
                    let ri = r0 + i;
                    let row = &mut sc[i * w..(i + 1) * w];

                    // this row only reaches keys within +/-win, the rest are masked to zero
                    let lo = ri.saturating_sub(win).max(c0) - c0;
                    let hi = (ri + win + 1).min(c1) - c0;

                    let mut mx = sink;
                    for z in row[lo..hi].iter() {
                        if *z > mx {
                            mx = *z;
                        }
                    }
                    let mut sum = (sink - mx).exp();
                    for z in row[lo..hi].iter_mut() {
                        let e = (*z - mx).exp();
                        *z = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for z in row[..lo].iter_mut() {
                        *z = 0.0;
                    }
                    for z in row[lo..hi].iter_mut() {
                        *z *= inv;
                    }
                    for z in row[hi..].iter_mut() {
                        *z = 0.0;
                    }
                }

                unsafe {
                    gemm::gemm(
                        t,
                        hd,
                        w,
                        o[r0 * hd..].as_mut_ptr(),
                        1,
                        hd as isize,
                        false,
                        sc.as_ptr(),
                        1,
                        w as isize,
                        vh[c0 * hd..].as_ptr(),
                        1,
                        hd as isize,
                        0f32,
                        1f32,
                        false,
                        false,
                        false,
                        gemm::Parallelism::None,
                    );
                }
                r0 += t;
            }
            o
        })
        .collect();

    let mut flat = Vec::with_capacity(hh * n * hd);
    for h in heads {
        flat.extend_from_slice(&h);
    }
    Tensor::from_vec(flat, (1, hh, n, hd), dev)
}

/// Largest `top_k` of each row, softmaxed over the selected logits only. The strict `>`
/// keeps torch's stable tie-break. Returns, per expert, the tokens routed to it and their weight.
pub(super) fn route_top_k(
    logits: &[f32],
    n_tok: usize,
    n_exp: usize,
    top_k: usize,
) -> Vec<Vec<(u32, f32)>> {
    const MAX_TOP_K: usize = 4;
    assert!(top_k <= MAX_TOP_K, "route_top_k supports top_k <= 4");

    let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_exp];

    for tok in 0..n_tok {
        let row = &logits[tok * n_exp..(tok + 1) * n_exp];

        let mut top: [(u32, f32); MAX_TOP_K] = [(0, f32::NEG_INFINITY); MAX_TOP_K];
        for (e, &v) in row.iter().enumerate() {
            if v > top[MAX_TOP_K - 1].1 {
                let mut j = MAX_TOP_K - 1;
                while j > 0 && v > top[j - 1].1 {
                    top[j] = top[j - 1];
                    j -= 1;
                }
                top[j] = (e as u32, v);
            }
        }
        let chosen = &top[..top_k];

        let max = chosen.iter().map(|&(_, v)| v).fold(f32::MIN, f32::max);
        let exps: [f32; MAX_TOP_K] = std::array::from_fn(|s| {
            if s < top_k {
                (chosen[s].1 - max).exp()
            } else {
                0.0
            }
        });
        let sum: f32 = exps[..top_k].iter().sum();

        // HF divides by top_k here and multiplies the block output by top_k, which cancels
        for (slot, &(e, _)) in chosen.iter().enumerate() {
            per_expert[e as usize].push((tok as u32, exps[slot] / sum));
        }
    }

    per_expert
}

/// Interleaved rope with the attention scale folded in, in one pass over `[1, heads, n, hd]`.
/// The candle op chain allocates about eight intermediates of the same size.
pub(super) fn rope_scale(
    x: &Tensor,
    cos: &[f32],
    sin: &[f32],
    n: usize,
    heads: usize,
    hd: usize,
    scale: f32,
) -> Result<Tensor> {
    let (x_all, _g) = cpu_f32(x, heads * n * hd)?;
    let half = hd / 2;

    let mut out = vec![0f32; heads * n * hd];
    out.par_chunks_mut(n * hd)
        .enumerate()
        .for_each(|(head, dst)| {
            let src = &x_all[head * n * hd..(head + 1) * n * hd];
            for p in 0..n {
                let (s, d) = (&src[p * hd..(p + 1) * hd], &mut dst[p * hd..(p + 1) * hd]);
                for i in 0..half {
                    let (c, sn) = (cos[p * half + i], sin[p * half + i]);
                    let (x0, x1) = (s[2 * i], s[2 * i + 1]);
                    d[2 * i] = (x0 * c - x1 * sn) * scale;
                    d[2 * i + 1] = (x1 * c + x0 * sn) * scale;
                }
            }
        });

    Tensor::from_vec(out, (1, heads, n, hd), x.device())
}

/// Expert-parallel MoE over dense f32 weights. `gate_up` is `[n_exp, h, 2*inter]` with gate and
/// up as concatenated halves; `down` is `[n_exp, inter, h]`. Deterministic: tasks run in
/// ascending expert then ascending row order.
#[allow(clippy::too_many_arguments)]
pub(super) fn moe_cpu(
    xs: &Tensor,
    gate_up: &Tensor,
    gate_up_bias: &Tensor,
    down: &Tensor,
    down_bias: &Tensor,
    per_expert: &[Vec<(u32, f32)>],
    n_tok: usize,
    h: usize,
    inter: usize,
) -> Result<Tensor> {
    let dev = xs.device();
    let n_exp = per_expert.len();
    let (x_all, _xg) = cpu_f32(xs, n_tok * h)?;
    let (gu_all, _gg) = cpu_f32(gate_up, n_exp * h * 2 * inter)?;
    let (gub_all, _gbg) = cpu_f32(gate_up_bias, n_exp * 2 * inter)?;
    let (dn_all, _dg) = cpu_f32(down, n_exp * inter * h)?;
    let (dnb_all, _dbg) = cpu_f32(down_bias, n_exp * h)?;

    // one task per expert row-block; each task's gemms run single-threaded, tasks run in parallel
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    for (e, toks) in per_expert.iter().enumerate() {
        let mut off = 0;
        while off < toks.len() {
            let len = EXPERT_ROW_BLOCK.min(toks.len() - off);
            tasks.push((e, off, len));
            off += len;
        }
    }

    let results: Vec<Vec<f32>> = tasks
        .par_iter()
        .map(|&(e, off, m)| {
            let toks = &per_expert[e][off..off + m];
            let gu_w = &gu_all[e * h * 2 * inter..];
            let dn_w = &dn_all[e * inter * h..];

            let mut a = vec![0f32; m * h];
            for (r, (tok, _)) in toks.iter().enumerate() {
                let t = *tok as usize;
                a[r * h..(r + 1) * h].copy_from_slice(&x_all[t * h..(t + 1) * h]);
            }

            let mut gu = vec![0f32; m * 2 * inter];
            unsafe {
                gemm::gemm(
                    m,
                    2 * inter,
                    h,
                    gu.as_mut_ptr(),
                    1,
                    (2 * inter) as isize,
                    false,
                    a.as_ptr(),
                    1,
                    h as isize,
                    gu_w.as_ptr(),
                    1,
                    (2 * inter) as isize,
                    0f32,
                    1f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }

            let gub = &gub_all[e * 2 * inter..e * 2 * inter + 2 * inter];
            let mut act = vec![0f32; m * inter];
            for r in 0..m {
                let src = &gu[r * 2 * inter..(r + 1) * 2 * inter];
                let dst = &mut act[r * inter..(r + 1) * inter];
                for j in 0..inter {
                    let g = (src[j] + gub[j]).min(SWIGLU_LIMIT as f32);
                    let u = (src[inter + j] + gub[inter + j])
                        .clamp(-(SWIGLU_LIMIT as f32), SWIGLU_LIMIT as f32);
                    let sig = 1.0 / (1.0 + (-(SWIGLU_ALPHA as f32) * g).exp());
                    dst[j] = (u + 1.0) * (g * sig);
                }
            }

            let mut y = vec![0f32; m * h];
            unsafe {
                gemm::gemm(
                    m,
                    h,
                    inter,
                    y.as_mut_ptr(),
                    1,
                    h as isize,
                    false,
                    act.as_ptr(),
                    1,
                    inter as isize,
                    dn_w.as_ptr(),
                    1,
                    h as isize,
                    0f32,
                    1f32,
                    false,
                    false,
                    false,
                    gemm::Parallelism::None,
                );
            }

            let db = &dnb_all[e * h..e * h + h];
            for (r, (_, w)) in toks.iter().enumerate() {
                let row = &mut y[r * h..(r + 1) * h];
                for j in 0..h {
                    row[j] = (row[j] + db[j]) * w;
                }
            }
            y
        })
        .collect();

    // deterministic accumulation: tasks are in ascending expert then ascending row order
    let mut out = vec![0f32; n_tok * h];
    for ((e, off, m), y) in tasks.iter().zip(&results) {
        for (r, (tok, _)) in per_expert[*e][*off..*off + *m].iter().enumerate() {
            let t = *tok as usize;
            let dst = &mut out[t * h..(t + 1) * h];
            for (d, s) in dst.iter_mut().zip(&y[r * h..(r + 1) * h]) {
                *d += s;
            }
        }
    }

    Tensor::from_vec(out, (n_tok, h), dev)
}
