#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder};
use mistralrs_quant::softmax_with_sinks;
use rayon::prelude::*;

use crate::layers_masker::BidirectionalMasker;

use super::config::Config;

const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;

// attention is a symmetric +/-128 band, so process queries in tiles that only touch reachable keys
const Q_TILE: usize = 256;

// borrow a contiguous cpu f32 tensor as a flat slice; the returned guard keeps the storage alive
fn cpu_f32<'a>(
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

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn new(size: usize, eps: f64, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            weight: vb.get(size, "weight")?,
            eps,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let variance = xs.sqr()?.mean_keepdim(D::Minus1)?;
        let xs = xs.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        xs.broadcast_mul(&self.weight)
    }
}

/// YaRN rope. Unlike gpt-oss this model rotates adjacent pairs (`x[..., ::2]` with
/// `x[..., 1::2]`) rather than halves, and it sets `truncate: false`, so the correction range
/// is not rounded.
struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    fn new(cfg: &Config, max_pos: usize, dev: &Device) -> Result<Self> {
        let rope = &cfg.rope_parameters;
        let dim = cfg.head_dim;
        let base = rope.rope_theta;

        let find_correction_dim = |num_rot: f64| -> f64 {
            (dim as f64
                * (rope.original_max_position_embeddings as f64
                    / (num_rot * 2.0 * std::f64::consts::PI))
                    .ln())
                / (2.0 * base.ln())
        };

        let mut low = find_correction_dim(rope.beta_fast);
        let mut high = find_correction_dim(rope.beta_slow);
        if rope.truncate {
            low = low.floor();
            high = high.ceil();
        }
        low = low.max(0.0);
        high = high.min((dim - 1) as f64);

        let half = dim / 2;
        let range = if (high - low).abs() < 0.001 {
            0.001
        } else {
            high - low
        };

        let inv_freq: Vec<f32> = (0..half)
            .map(|i| {
                let extrap = 1.0 / base.powf((2 * i) as f64 / dim as f64);
                let interp = extrap / rope.factor;
                let ramp = ((i as f64 - low) / range).clamp(0.0, 1.0);
                (interp * ramp + extrap * (1.0 - ramp)) as f32
            })
            .collect();

        // the magnitude scaling rope_yarn would otherwise derive
        let attn_scale = 0.1 * rope.factor.ln() + 1.0;

        let inv_freq = Tensor::from_vec(inv_freq, (1, half), dev)?;
        let t = Tensor::arange(0u32, max_pos as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_pos, 1))?;
        let freqs = t.matmul(&inv_freq)?;

        Ok(Self {
            cos: (freqs.cos()? * attn_scale)?,
            sin: (freqs.sin()? * attn_scale)?,
        })
    }

    /// `xs` is `[b, h, n, head_dim]`, positions are `0..n`.
    fn apply(&self, xs: &Tensor, n: usize) -> Result<Tensor> {
        let (b, h, _, dim) = xs.dims4()?;
        let half = dim / 2;

        let cos = self.cos.narrow(0, 0, n)?.reshape((1, 1, n, half))?;
        let sin = self.sin.narrow(0, 0, n)?.reshape((1, 1, n, half))?;

        let xs = xs.reshape((b, h, n, half, 2))?;
        let x0 = xs.narrow(D::Minus1, 0, 1)?.squeeze(D::Minus1)?;
        let x1 = xs.narrow(D::Minus1, 1, 1)?.squeeze(D::Minus1)?;

        let o0 = (x0.broadcast_mul(&cos)? - x1.broadcast_mul(&sin)?)?;
        let o1 = (x1.broadcast_mul(&cos)? + x0.broadcast_mul(&sin)?)?;

        Tensor::stack(&[o0, o1], D::Minus1)?.reshape((b, h, n, dim))
    }
}

struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    sinks: Tensor,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    window: usize,
}

impl Attention {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let hd = cfg.head_dim;
        let (nh, nkv) = (cfg.num_attention_heads, cfg.num_key_value_heads);

        Ok(Self {
            q: candle_nn::linear(cfg.hidden_size, nh * hd, vb.pp("q_proj"))?,
            k: candle_nn::linear(cfg.hidden_size, nkv * hd, vb.pp("k_proj"))?,
            v: candle_nn::linear(cfg.hidden_size, nkv * hd, vb.pp("v_proj"))?,
            o: candle_nn::linear(nh * hd, cfg.hidden_size, vb.pp("o_proj"))?,
            sinks: vb.get(nh, "sinks")?,
            n_head: nh,
            n_kv_head: nkv,
            head_dim: hd,
            window: cfg.sliding_window,
        })
    }

    fn repeat_kv(&self, xs: Tensor) -> Result<Tensor> {
        let n_rep = self.n_head / self.n_kv_head;
        if n_rep == 1 {
            return Ok(xs);
        }
        let (b, nkv, n, hd) = xs.dims4()?;
        xs.unsqueeze(2)?
            .expand((b, nkv, n_rep, n, hd))?
            .reshape((b, nkv * n_rep, n, hd))
    }

    fn forward(&self, xs: &Tensor, mask: &Tensor, rotary: &Rotary) -> Result<Tensor> {
        let (b, n, _) = xs.dims3()?;

        let reshape = |t: Tensor, heads: usize| -> Result<Tensor> {
            t.reshape((b, n, heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };

        let q = reshape(self.q.forward(xs)?, self.n_head)?;
        let k = reshape(self.k.forward(xs)?, self.n_kv_head)?;
        let v = reshape(self.v.forward(xs)?, self.n_kv_head)?;

        let q = rotary.apply(&q, n)?;
        let k = rotary.apply(&k, n)?;

        // the scale is applied to q and k separately, which nets the usual 1/sqrt(head_dim)
        let scale = (self.head_dim as f64).powf(-0.25);
        let q = (q * scale)?;
        let k = (k * scale)?;

        let k = self.repeat_kv(k)?.contiguous()?;
        let v = self.repeat_kv(v)?.contiguous()?;

        let out = self.banded_attention(&q, &k, &v, mask, n)?;

        self.o.forward(
            &out.transpose(1, 2)?
                .reshape((b, n, self.n_head * self.head_dim))?,
        )
    }

    // Hand-rolled +/-window attention: parallel over heads, direct single-threaded gemm per tile,
    // sink+mask softmax inlined. Avoids candle firing a 24-thread fork-join per tiny per-head matmul.
    fn banded_attention(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: &Tensor,
        n: usize,
    ) -> Result<Tensor> {
        let hh = self.n_head;
        let hd = self.head_dim;
        let win = self.window;
        let dev = q.device();

        // the banded kernel is cpu-only; other devices take the dense candle path
        if !dev.is_cpu() {
            let att = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
            let att = softmax_with_sinks(&att, &self.sinks, Some(mask))?;
            return att.matmul(v);
        }

        let (q_all, _qg) = cpu_f32(q, hh * n * hd)?;
        let (k_all, _kg) = cpu_f32(k, hh * n * hd)?;
        let (v_all, _vg) = cpu_f32(v, hh * n * hd)?;
        let (m_all, _mg) = cpu_f32(mask, n * n)?;
        let sinks = self.sinks.to_vec1::<f32>()?;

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
}

struct Moe {
    router: Linear,
    /// `[n_exp, hidden, 2 * intermediate]` contiguous, gate and up are concatenated halves
    gate_up: Tensor,
    gate_up_bias: Tensor,
    /// `[n_exp, intermediate, hidden]` contiguous
    down: Tensor,
    down_bias: Tensor,
    n_exp: usize,
    top_k: usize,
    inter: usize,
}

impl Moe {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let n_exp = cfg.num_local_experts;
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);

        let vb_e = vb.pp("experts");
        Ok(Self {
            router: candle_nn::linear(h, n_exp, vb.pp("router"))?,
            gate_up: vb_e.get((n_exp, h, 2 * i), "gate_up_proj")?.contiguous()?,
            gate_up_bias: vb_e
                .get((n_exp, 2 * i), "gate_up_proj_bias")?
                .contiguous()?,
            down: vb_e.get((n_exp, i, h), "down_proj")?.contiguous()?,
            down_bias: vb_e.get((n_exp, h), "down_proj_bias")?.contiguous()?,
            n_exp,
            top_k: cfg.num_experts_per_tok,
            inter: i,
        })
    }

    fn forward_candle(
        &self,
        xs: &Tensor,
        per_expert: &[Vec<(u32, f32)>],
        b: usize,
        n: usize,
        h: usize,
    ) -> Result<Tensor> {
        let dev = xs.device();
        let mut out = Tensor::zeros((b * n, h), DType::F32, dev)?;

        for (e, toks) in per_expert.iter().enumerate() {
            if toks.is_empty() {
                continue;
            }

            let idx: Vec<u32> = toks.iter().map(|(t, _)| *t).collect();
            let weights: Vec<f32> = toks.iter().map(|(_, w)| *w).collect();
            let m = idx.len();

            let idx = Tensor::from_vec(idx, m, dev)?;
            let x_e = xs.index_select(&idx, 0)?;

            let gu = x_e
                .matmul(&self.gate_up.i(e)?.contiguous()?)?
                .broadcast_add(&self.gate_up_bias.i(e)?)?;

            let gate = gu.narrow(1, 0, self.inter)?;
            let up = gu.narrow(1, self.inter, self.inter)?;

            let gate = gate.clamp(f32::NEG_INFINITY, SWIGLU_LIMIT as f32)?;
            let up = up.clamp(-SWIGLU_LIMIT as f32, SWIGLU_LIMIT as f32)?;

            let glu = (&gate * candle_nn::ops::sigmoid(&(&gate * SWIGLU_ALPHA)?)?)?;
            let act = ((up + 1.0)? * glu)?;

            let y = act
                .matmul(&self.down.i(e)?.contiguous()?)?
                .broadcast_add(&self.down_bias.i(e)?)?;

            let w = Tensor::from_vec(weights, (m, 1), dev)?;
            out = out.index_add(&idx, &y.broadcast_mul(&w)?, 0)?;
        }

        out.reshape((b, n, h))
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, n, h) = xs.dims3()?;
        let xs = xs.reshape((b * n, h))?;
        let dev = xs.device();

        let logits = self.router.forward(&xs)?.to_dtype(DType::F32)?;
        let logits = logits.flatten_all()?.to_vec1::<f32>()?;

        // route on the host: allocation-free top-k scan, strict > preserves the stable torch tie-break
        let n_exp = self.n_exp;
        let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_exp];
        for tok in 0..b * n {
            let row = &logits[tok * n_exp..(tok + 1) * n_exp];
            let mut top: [(u32, f32); 4] = [(0, f32::NEG_INFINITY); 4];
            for (e, &v) in row.iter().enumerate() {
                if v > top[3].1 {
                    let mut j = 3;
                    while j > 0 && v > top[j - 1].1 {
                        top[j] = top[j - 1];
                        j -= 1;
                    }
                    top[j] = (e as u32, v);
                }
            }
            let chosen = &top[..self.top_k];

            let max = chosen.iter().map(|&(_, v)| v).fold(f32::MIN, f32::max);
            let exps: [f32; 4] = std::array::from_fn(|s| {
                if s < self.top_k {
                    (chosen[s].1 - max).exp()
                } else {
                    0.0
                }
            });
            let sum: f32 = exps[..self.top_k].iter().sum();

            // HF divides by top_k here and multiplies the block output by top_k, which cancels
            for (slot, &(e, _)) in chosen.iter().enumerate() {
                per_expert[e as usize].push((tok as u32, exps[slot] / sum));
            }
        }

        // the fused gemm path is cpu-only; other devices take the candle path
        if !dev.is_cpu() {
            return self.forward_candle(&xs, &per_expert, b, n, h);
        }

        debug_assert!(xs.is_contiguous());
        let inter = self.inter;
        let (x_all, _xg) = cpu_f32(&xs, b * n * h)?;
        let (gu_all, _gg) = cpu_f32(&self.gate_up, self.n_exp * h * 2 * inter)?;
        let (gub_all, _gbg) = cpu_f32(&self.gate_up_bias, self.n_exp * 2 * inter)?;
        let (dn_all, _dg) = cpu_f32(&self.down, self.n_exp * inter * h)?;
        let (dnb_all, _dbg) = cpu_f32(&self.down_bias, self.n_exp * h)?;

        // one output buffer per expert, computed in parallel; each expert's gemms run single-threaded
        let results: Vec<(usize, Vec<f32>)> = per_expert
            .par_iter()
            .enumerate()
            .filter(|(_, toks)| !toks.is_empty())
            .map(|(e, toks)| {
                let m = toks.len();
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
                (e, y)
            })
            .collect();

        // deterministic accumulation: ascending expert order (collect preserves input order), tokens ascending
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
}

struct Layer {
    attn: Attention,
    moe: Moe,
    input_norm: RmsNorm,
    post_attn_norm: RmsNorm,
}

impl Layer {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            attn: Attention::new(cfg, vb.pp("self_attn"))?,
            moe: Moe::new(cfg, vb.pp("mlp"))?,
            input_norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb.pp("input_layernorm"))?,
            post_attn_norm: RmsNorm::new(
                cfg.hidden_size,
                cfg.rms_norm_eps,
                vb.pp("post_attention_layernorm"),
            )?,
        })
    }

    fn forward(&self, xs: &Tensor, mask: &Tensor, rotary: &Rotary) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_norm.forward(xs)?;
        let xs = (self.attn.forward(&xs, mask, rotary)? + residual)?;

        let residual = &xs;
        let normed = self.post_attn_norm.forward(&xs)?;
        self.moe.forward(&normed)? + residual
    }
}

pub struct PrivacyFilter {
    embed: candle_nn::Embedding,
    layers: Vec<Layer>,
    norm: RmsNorm,
    score: Linear,
    rotary: Rotary,
    sliding_window: usize,
    device: Device,
}

impl PrivacyFilter {
    pub fn new(cfg: &Config, vb: VarBuilder, max_pos: usize) -> Result<Self> {
        let vb_m = vb.pp("model");

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Layer::new(cfg, vb_m.pp("layers").pp(i))?);
        }

        Ok(Self {
            embed: candle_nn::embedding(cfg.vocab_size, cfg.hidden_size, vb_m.pp("embed_tokens"))?,
            layers,
            norm: RmsNorm::new(cfg.hidden_size, cfg.rms_norm_eps, vb_m.pp("norm"))?,
            score: candle_nn::linear(cfg.hidden_size, cfg.num_labels(), vb.pp("score"))?,
            rotary: Rotary::new(cfg, max_pos, vb.device())?,
            sliding_window: cfg.sliding_window,
            device: vb.device().clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `input_ids` is `[1, n]`, returns per-token logits `[n, num_labels]`.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let mut xs = self.embed.forward(input_ids)?;
        let n = xs.dim(1)?;

        // make_swa_mask keeps abs(i - j) < sliding_window, and the model wants <=, so add one
        let mask = BidirectionalMasker.make_sliding_mask(
            input_ids,
            xs.dtype(),
            self.sliding_window + 1,
        )?;
        let mask = mask.reshape((1, 1, n, n))?;

        for layer in &self.layers {
            xs = layer.forward(&xs, &mask, &self.rotary)?;
        }

        let xs = self.norm.forward(&xs)?;
        self.score.forward(&xs)?.squeeze(0)
    }
}
