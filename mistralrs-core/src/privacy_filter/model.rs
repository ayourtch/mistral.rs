#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder};
use rayon::prelude::*;

use super::kernels::{self, cpu_f32};

use crate::layers_masker::BidirectionalMasker;

use super::config::Config;

const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;

// expert load is heavily skewed (median 4 tokens, max ~700), so split big experts into
// row blocks; otherwise one long task sets the makespan for the whole layer
const EXPERT_ROW_BLOCK: usize = 128;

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
    cos_v: Vec<f32>,
    sin_v: Vec<f32>,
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

        let cos = (freqs.cos()? * attn_scale)?;
        let sin = (freqs.sin()? * attn_scale)?;
        let (cos_v, sin_v) = if dev.is_cpu() {
            (
                cos.flatten_all()?.to_vec1::<f32>()?,
                sin.flatten_all()?.to_vec1::<f32>()?,
            )
        } else {
            (Vec::new(), Vec::new())
        };

        Ok(Self {
            cos,
            sin,
            cos_v,
            sin_v,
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

    fn forward(&self, xs: &Tensor, mask: Option<&Tensor>, rotary: &Rotary) -> Result<Tensor> {
        let (b, n, _) = xs.dims3()?;

        let reshape = |t: Tensor, heads: usize| -> Result<Tensor> {
            t.reshape((b, n, heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };

        let q = reshape(self.q.forward(xs)?, self.n_head)?;
        let k = reshape(self.k.forward(xs)?, self.n_kv_head)?;
        let v = reshape(self.v.forward(xs)?, self.n_kv_head)?;

        // the scale is applied to q and k separately, which nets the usual 1/sqrt(head_dim)
        let scale = (self.head_dim as f64).powf(-0.25);
        let (q, k) = if xs.device().is_cpu() {
            let hd = self.head_dim;
            let f = scale as f32;
            (
                kernels::rope_scale(&q, &rotary.cos_v, &rotary.sin_v, n, self.n_head, hd, f)?,
                kernels::rope_scale(&k, &rotary.cos_v, &rotary.sin_v, n, self.n_kv_head, hd, f)?,
            )
        } else {
            (
                (rotary.apply(&q, n)? * scale)?,
                (rotary.apply(&k, n)? * scale)?,
            )
        };

        let out = kernels::banded_attention(
            &q,
            &k,
            &v,
            mask,
            &self.sinks,
            n,
            self.n_head,
            self.n_kv_head,
            self.head_dim,
            self.window,
        )?;

        self.o.forward(
            &out.transpose(1, 2)?
                .reshape((b, n, self.n_head * self.head_dim))?,
        )
    }

    // Hand-rolled +/-window attention: parallel over heads, direct single-threaded gemm per tile,
    // sink+mask softmax inlined. Avoids candle firing a 24-thread fork-join per tiny per-head matmul.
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

        let per_expert = kernels::route_top_k(&logits, b * n, self.n_exp, self.top_k);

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
        let mut out = vec![0f32; b * n * h];
        for ((e, off, m), y) in tasks.iter().zip(&results) {
            for (r, (tok, _)) in per_expert[*e][*off..*off + *m].iter().enumerate() {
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

    fn forward(&self, xs: &Tensor, mask: Option<&Tensor>, rotary: &Rotary) -> Result<Tensor> {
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
    /// Loads from safetensors, building the layers in parallel. The bf16 -> f32 conversion
    /// touches ~5.6 GB and is dominated by minor faults, so doing it on one thread is slow.
    /// `VarBuilder` is not `Sync`, so each worker mmaps the file itself; the mapping is virtual.
    pub fn from_safetensors(
        cfg: &Config,
        path: &std::path::Path,
        device: &Device,
        max_pos: usize,
    ) -> Result<Self> {
        let open = || -> Result<VarBuilder<'static>> {
            unsafe { VarBuilder::from_mmaped_safetensors(&[path], DType::F32, device) }
        };

        let layers = (0..cfg.num_hidden_layers)
            .into_par_iter()
            .map(|i| {
                let vb = open()?;
                Layer::new(cfg, vb.pp("model").pp("layers").pp(i))
            })
            .collect::<Result<Vec<_>>>()?;

        let vb = open()?;
        Self::assemble(cfg, vb, layers, max_pos)
    }

    pub fn new(cfg: &Config, vb: VarBuilder, max_pos: usize) -> Result<Self> {
        let vb_m = vb.pp("model");

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(Layer::new(cfg, vb_m.pp("layers").pp(i))?);
        }

        Self::assemble(cfg, vb, layers, max_pos)
    }

    fn assemble(cfg: &Config, vb: VarBuilder, layers: Vec<Layer>, max_pos: usize) -> Result<Self> {
        let vb_m = vb.pp("model");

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

        // the cpu kernel derives the band from the row index; only the dense fallback needs a mask
        let mask = if xs.device().is_cpu() {
            None
        } else {
            // make_swa_mask keeps abs(i - j) < sliding_window, and the model wants <=, so add one
            let m = BidirectionalMasker.make_sliding_mask(
                input_ids,
                xs.dtype(),
                self.sliding_window + 1,
            )?;
            Some(m.reshape((1, 1, n, n))?)
        };

        for layer in &self.layers {
            xs = layer.forward(&xs, mask.as_ref(), &self.rotary)?;
        }

        let xs = self.norm.forward(&xs)?;
        self.score.forward(&xs)?.squeeze(0)
    }
}
