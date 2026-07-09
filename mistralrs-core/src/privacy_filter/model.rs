#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use candle_core::{DType, Device, IndexOp, Result, Tensor, D};
use candle_nn::{Linear, Module, VarBuilder};
use mistralrs_quant::softmax_with_sinks;

use crate::layers_masker::BidirectionalMasker;

use super::config::Config;

const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;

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

        let att = q.matmul(&k.transpose(2, 3)?.contiguous()?)?;
        let att = softmax_with_sinks(&att, &self.sinks, Some(mask))?;

        let out = att.matmul(&v)?;
        self.o.forward(
            &out.transpose(1, 2)?
                .reshape((b, n, self.n_head * self.head_dim))?,
        )
    }
}

struct Moe {
    router: Linear,
    /// per-expert `[hidden, 2 * intermediate]`, gate and up are concatenated halves
    gate_up: Vec<Tensor>,
    gate_up_bias: Vec<Tensor>,
    /// per-expert `[intermediate, hidden]`
    down: Vec<Tensor>,
    down_bias: Vec<Tensor>,
    top_k: usize,
    inter: usize,
}

impl Moe {
    fn new(cfg: &Config, vb: VarBuilder) -> Result<Self> {
        let n_exp = cfg.num_local_experts;
        let (h, i) = (cfg.hidden_size, cfg.intermediate_size);

        let vb_e = vb.pp("experts");
        let gate_up_all = vb_e.get((n_exp, h, 2 * i), "gate_up_proj")?;
        let gate_up_bias_all = vb_e.get((n_exp, 2 * i), "gate_up_proj_bias")?;
        let down_all = vb_e.get((n_exp, i, h), "down_proj")?;
        let down_bias_all = vb_e.get((n_exp, h), "down_proj_bias")?;

        let slice = |t: &Tensor| -> Result<Vec<Tensor>> {
            (0..n_exp).map(|e| t.i(e)?.contiguous()).collect()
        };

        Ok(Self {
            router: candle_nn::linear(h, n_exp, vb.pp("router"))?,
            gate_up: slice(&gate_up_all)?,
            gate_up_bias: slice(&gate_up_bias_all)?,
            down: slice(&down_all)?,
            down_bias: slice(&down_bias_all)?,
            top_k: cfg.num_experts_per_tok,
            inter: i,
        })
    }

    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, n, h) = xs.dims3()?;
        let xs = xs.reshape((b * n, h))?;
        let dev = xs.device();

        let logits = self.router.forward(&xs)?.to_dtype(DType::F32)?;
        let logits = logits.to_vec2::<f32>()?;

        // route on the host: top-k of 128 is cheap and keeps the tie-break identical to torch
        let n_exp = self.gate_up.len();
        let mut per_expert: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n_exp];
        for (tok, row) in logits.iter().enumerate() {
            let mut order: Vec<usize> = (0..n_exp).collect();
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]));
            let chosen = &order[..self.top_k];

            let max = chosen.iter().map(|&e| row[e]).fold(f32::MIN, f32::max);
            let exps: Vec<f32> = chosen.iter().map(|&e| (row[e] - max).exp()).collect();
            let sum: f32 = exps.iter().sum();

            // HF divides by top_k here and multiplies the block output by top_k, which cancels
            for (slot, &e) in chosen.iter().enumerate() {
                per_expert[e].push((tok as u32, exps[slot] / sum));
            }
        }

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
                .matmul(&self.gate_up[e])?
                .broadcast_add(&self.gate_up_bias[e])?;

            // gate and up are concatenated halves here, unlike gpt-oss which interleaves them
            let gate = gu.narrow(1, 0, self.inter)?;
            let up = gu.narrow(1, self.inter, self.inter)?;

            let gate = gate.clamp(f32::NEG_INFINITY, SWIGLU_LIMIT as f32)?;
            let up = up.clamp(-SWIGLU_LIMIT as f32, SWIGLU_LIMIT as f32)?;

            let glu = (&gate * candle_nn::ops::sigmoid(&(&gate * SWIGLU_ALPHA)?)?)?;
            let act = ((up + 1.0)? * glu)?;

            let y = act
                .matmul(&self.down[e])?
                .broadcast_add(&self.down_bias[e])?;

            let w = Tensor::from_vec(weights, (m, 1), dev)?;
            let y = y.broadcast_mul(&w)?;

            out = out.index_add(&idx, &y, 0)?;
        }

        out.reshape((b, n, h))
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
