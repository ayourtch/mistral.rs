#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! CPU kernels shared by the safetensors and gguf backends.

use candle_core::{Result, Tensor};
use mistralrs_quant::softmax_with_sinks;
use rayon::prelude::*;

// attention is a symmetric band, so process queries in tiles that only touch reachable keys
const Q_TILE: usize = 256;

/// Borrows a contiguous cpu f32 tensor as a flat slice; the guard keeps the storage alive.
pub(super) fn cpu_f32<'a>(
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
#[allow(clippy::too_many_arguments)]
pub(super) fn banded_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    mask: &Tensor,
    sinks_t: &Tensor,
    n: usize,
    hh: usize,
    hd: usize,
    win: usize,
) -> Result<Tensor> {
    let dev = q.device();

    // the banded kernel is cpu-only; other devices take the dense candle path
    if !dev.is_cpu() {
        let att = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let att = softmax_with_sinks(&att, sinks_t, Some(mask))?;
        return att.matmul(v);
    }

    let (q_all, _qg) = cpu_f32(q, hh * n * hd)?;
    let (k_all, _kg) = cpu_f32(k, hh * n * hd)?;
    let (v_all, _vg) = cpu_f32(v, hh * n * hd)?;
    let (m_all, _mg) = cpu_f32(mask, n * n)?;
    let sinks = sinks_t.to_vec1::<f32>()?;

    let heads: Vec<Vec<f32>> = (0..hh)
        .into_par_iter()
        .map(|head| {
            let qh = &q_all[head * n * hd..(head + 1) * n * hd];
            let kh = &k_all[head * n * hd..(head + 1) * n * hd];
            let vh = &v_all[head * n * hd..(head + 1) * n * hd];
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
                    let mrow = &m_all[ri * n + c0..ri * n + c0 + w];
                    let mut mx = sink;
                    for j in 0..w {
                        let z = row[j] + mrow[j];
                        row[j] = z;
                        if z > mx {
                            mx = z;
                        }
                    }
                    let mut sum = (sink - mx).exp();
                    for z in row.iter_mut() {
                        let e = (*z - mx).exp();
                        *z = e;
                        sum += e;
                    }
                    let inv = 1.0 / sum;
                    for z in row.iter_mut() {
                        *z *= inv;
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
