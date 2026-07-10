#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Loads the privacy-filter GGUF produced by the llama.cpp side of this project.
//!
//! Two things the GGUF already did for us: `gate_up_proj` arrives pre-split into
//! `ffn_gate_exps` / `ffn_up_exps`, and the YaRN ramp is baked into a `rope_freqs` tensor
//! (the checkpoint sets `truncate: false`, which ggml could not express any other way), so
//! rope is `theta = pos * inv_extrap / freq_factor` with a plain magnitude scale.

use std::fs::File;
use std::path::Path;

use candle_core::quantized::{gguf_file, GgmlDType, QMatMul, QStorage, QTensor};
use candle_core::{DType, Device, IndexOp, Module, Result, Tensor, D};

use rayon::prelude::*;

use super::kernels;
use crate::layers_masker::BidirectionalMasker;

const SWIGLU_ALPHA: f64 = 1.702;
const SWIGLU_LIMIT: f64 = 7.0;
const ARCH: &str = "privacy-filter";

// expert load is heavily skewed (median 4 tokens, max ~700), so split big experts into row
// blocks; otherwise one long task sets the makespan for the whole layer
const EXPERT_ROW_BLOCK: usize = 128;

fn meta_u32(ct: &gguf_file::Content, key: &str) -> Result<u32> {
    ct.metadata
        .get(key)
        .ok_or_else(|| candle_core::Error::Msg(format!("missing gguf key {key}")))?
        .to_u32()
}

fn meta_f32(ct: &gguf_file::Content, key: &str) -> Result<f32> {
    ct.metadata
        .get(key)
        .ok_or_else(|| candle_core::Error::Msg(format!("missing gguf key {key}")))?
        .to_f32()
}

/// Dequantized, for norms and biases which the GGUF keeps in f32.
fn dense(ct: &gguf_file::Content, r: &mut File, name: &str, dev: &Device) -> Result<Tensor> {
    ct.tensor(r, name, dev)?.dequantize(dev)
}

fn qmatmul(ct: &gguf_file::Content, r: &mut File, name: &str, dev: &Device) -> Result<QMatMul> {
    QMatMul::from_qtensor(ct.tensor(r, name, dev)?)
}

/// Splits a stacked `[n_expert, out, in]` quantized tensor into one QMatMul per expert.
/// Each expert's blocks are contiguous, so this is a byte-range slice, not a dequantize.
fn expert_qmatmuls(
    ct: &gguf_file::Content,
    r: &mut File,
    name: &str,
    dev: &Device,
) -> Result<Vec<QMatMul>> {
    let info = ct
        .tensor_infos
        .get(name)
        .ok_or_else(|| candle_core::Error::Msg(format!("missing gguf tensor {name}")))?;

    let dims = info.shape.dims();
    if dims.len() != 3 {
        candle_core::bail!("{name}: expected a stacked expert tensor, got {dims:?}");
    }
    let (n_expert, out, inp) = (dims[0], dims[1], dims[2]);

    let dtype = info.ggml_dtype;

    // candle's cuda quantized matmul segfaults on these per-expert tensors as soon as an
    // expert receives more than one token; only the m == 1 vec path survives
    if !dev.is_cpu() && !matches!(dtype, GgmlDType::F32 | GgmlDType::F16) {
        candle_core::bail!(
            "{name}: quantized experts are cpu-only, pass --cpu or use an f16/f32 gguf"
        );
    }

    let per_expert_bytes = out * inp / dtype.block_size() * dtype.type_size();

    let start = ct.tensor_data_offset + info.offset;
    let mut raw = vec![0u8; per_expert_bytes * n_expert];
    use std::io::{Read, Seek, SeekFrom};
    r.seek(SeekFrom::Start(start))?;
    r.read_exact(&mut raw)?;

    (0..n_expert)
        .map(|e| {
            let bytes = &raw[e * per_expert_bytes..(e + 1) * per_expert_bytes];
            let storage = QStorage::from_data(bytes.into(), dev, dtype)?;
            QMatMul::from_qtensor(QTensor::new(storage, (out, inp))?)
        })
        .collect()
}

/// Builds the dense expert layout from an f32/f16 gguf. Returns None for quantized experts,
/// which keep the per-expert QMatMul path.
fn dense_experts(
    ct: &gguf_file::Content,
    r: &mut File,
    p: &str,
    dev: &Device,
) -> Result<Option<DenseExperts>> {
    let info = ct
        .tensor_infos
        .get(&format!("{p}.ffn_gate_exps.weight"))
        .ok_or_else(|| candle_core::Error::Msg(format!("missing {p}.ffn_gate_exps.weight")))?;
    if !matches!(info.ggml_dtype, GgmlDType::F32 | GgmlDType::F16) {
        return Ok(None);
    }

    let n_exp = info.shape.dims()[0];
    let inter = info.shape.dims()[1];
    let h = info.shape.dims()[2];

    // gguf stores [n_exp, out, in]; moe_cpu wants [n_exp, in, out]. Transposing with candle
    // would cost a dequantize, a transpose-contiguous and a cat: three passes over ~5 GB.
    let gate = dense(ct, r, &format!("{p}.ffn_gate_exps.weight"), dev)?;
    let up = dense(ct, r, &format!("{p}.ffn_up_exps.weight"), dev)?;

    let mut gu = vec![0f32; n_exp * h * 2 * inter];
    {
        let (g, _gg) = kernels::cpu_f32(&gate, n_exp * inter * h)?;
        let (u, _ug) = kernels::cpu_f32(&up, n_exp * inter * h)?;
        gu.par_chunks_mut(h * 2 * inter)
            .enumerate()
            .for_each(|(e, dst)| {
                let (gs, us) = (&g[e * inter * h..], &u[e * inter * h..]);
                for row in 0..h {
                    for c in 0..inter {
                        dst[row * 2 * inter + c] = gs[c * h + row];
                        dst[row * 2 * inter + inter + c] = us[c * h + row];
                    }
                }
            });
    }
    drop(gate);
    drop(up);

    let down_g = dense(ct, r, &format!("{p}.ffn_down_exps.weight"), dev)?;
    let mut dn = vec![0f32; n_exp * inter * h];
    {
        let (d, _dg) = kernels::cpu_f32(&down_g, n_exp * h * inter)?;
        dn.par_chunks_mut(inter * h)
            .enumerate()
            .for_each(|(e, dst)| {
                let ds = &d[e * h * inter..];
                for row in 0..inter {
                    for c in 0..h {
                        dst[row * h + c] = ds[c * inter + row];
                    }
                }
            });
    }
    drop(down_g);

    let gate_b = dense(ct, r, &format!("{p}.ffn_gate_exps.bias"), dev)?;
    let up_b = dense(ct, r, &format!("{p}.ffn_up_exps.bias"), dev)?;

    Ok(Some(DenseExperts {
        gate_up: Tensor::from_vec(gu, (n_exp, h, 2 * inter), dev)?,
        gate_up_bias: Tensor::cat(&[gate_b, up_b], 1)?.contiguous()?,
        down: Tensor::from_vec(dn, (n_exp, inter, h), dev)?,
        down_bias: dense(ct, r, &format!("{p}.ffn_down_exps.bias"), dev)?,
    }))
}

struct RmsNorm {
    weight: Tensor,
    eps: f64,
}

impl RmsNorm {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let variance = xs.sqr()?.mean_keepdim(D::Minus1)?;
        let xs = xs.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        xs.broadcast_mul(&self.weight)
    }
}

struct Rotary {
    cos: Tensor,
    sin: Tensor,
}

impl Rotary {
    /// `freq_factors` is the GGUF `rope_freqs` tensor: `theta = pos * inv_extrap / ff`.
    fn new(
        head_dim: usize,
        base: f64,
        attn_factor: f64,
        freq_factors: &Tensor,
        max_pos: usize,
        dev: &Device,
    ) -> Result<Self> {
        let half = head_dim / 2;
        let inv_extrap: Vec<f32> = (0..half)
            .map(|i| (1.0 / base.powf((2 * i) as f64 / head_dim as f64)) as f32)
            .collect();

        let inv_extrap = Tensor::from_vec(inv_extrap, (1, half), dev)?;
        let inv_freq = inv_extrap.broadcast_div(&freq_factors.reshape((1, half))?)?;

        let t = Tensor::arange(0u32, max_pos as u32, dev)?
            .to_dtype(DType::F32)?
            .reshape((max_pos, 1))?;
        let freqs = t.matmul(&inv_freq)?;

        Ok(Self {
            cos: (freqs.cos()? * attn_factor)?,
            sin: (freqs.sin()? * attn_factor)?,
        })
    }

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
    q: QMatMul,
    k: QMatMul,
    v: QMatMul,
    o: QMatMul,
    q_b: Tensor,
    k_b: Tensor,
    v_b: Tensor,
    o_b: Tensor,
    sinks: Tensor,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    window: usize,
}

impl Attention {
    fn forward(&self, xs: &Tensor, mask: Option<&Tensor>, rotary: &Rotary) -> Result<Tensor> {
        let (b, n, _) = xs.dims3()?;

        let proj = |m: &QMatMul, bias: &Tensor, heads: usize| -> Result<Tensor> {
            m.forward(xs)?
                .broadcast_add(bias)?
                .reshape((b, n, heads, self.head_dim))?
                .transpose(1, 2)?
                .contiguous()
        };

        let q = proj(&self.q, &self.q_b, self.n_head)?;
        let k = proj(&self.k, &self.k_b, self.n_kv_head)?;
        let v = proj(&self.v, &self.v_b, self.n_kv_head)?;

        let q = rotary.apply(&q, n)?;
        let k = rotary.apply(&k, n)?;

        let scale = (self.head_dim as f64).powf(-0.25);
        let q = (q * scale)?;
        let k = (k * scale)?;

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
        )?
        .transpose(1, 2)?
        .reshape((b, n, self.n_head * self.head_dim))?;

        self.o.forward(&out)?.broadcast_add(&self.o_b)
    }
}

/// f32/f16 gguf experts, laid out for `kernels::moe_cpu`: `gate_up` is `[n_exp, h, 2*inter]`
/// with gate and up as concatenated halves, `down` is `[n_exp, inter, h]`.
struct DenseExperts {
    gate_up: Tensor,
    gate_up_bias: Tensor,
    down: Tensor,
    down_bias: Tensor,
}

struct Moe {
    router: Tensor,
    router_b: Tensor,
    gate: Vec<QMatMul>,
    up: Vec<QMatMul>,
    down: Vec<QMatMul>,
    gate_b: Vec<Tensor>,
    up_b: Vec<Tensor>,
    down_b: Vec<Tensor>,
    top_k: usize,
    inter: usize,
    n_exp: usize,
    /// present when the gguf keeps the experts in f32/f16; then the direct-gemm path applies
    /// and the per-expert QMatMuls above are not built at all
    dense: Option<DenseExperts>,
}

impl Moe {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (b, n, h) = xs.dims3()?;
        let xs = xs.reshape((b * n, h))?;
        let dev = xs.device();

        let logits = xs
            .matmul(&self.router.t()?)?
            .broadcast_add(&self.router_b)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;

        let n_exp = self.n_exp;
        let per_expert = kernels::route_top_k(&logits, b * n, n_exp, self.top_k);

        if let (true, Some(d)) = (dev.is_cpu(), &self.dense) {
            let out = kernels::moe_cpu(
                &xs,
                &d.gate_up,
                &d.gate_up_bias,
                &d.down,
                &d.down_bias,
                &per_expert,
                b * n,
                h,
                self.inter,
            )?;
            return out.reshape((b, n, h));
        }

        // gather once into an expert-sorted permutation, then take zero-copy slices per expert
        let n_assign = b * n * self.top_k;
        let mut perm: Vec<u32> = Vec::with_capacity(n_assign);
        let mut weights: Vec<f32> = Vec::with_capacity(n_assign);
        let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(n_exp);

        for toks in per_expert.iter() {
            let beg = perm.len();
            for &(t, w) in toks {
                perm.push(t);
                weights.push(w);
            }
            offsets.push((beg, perm.len() - beg));
        }

        let perm_t = Tensor::from_vec(perm, n_assign, dev)?;
        let x_perm = xs.index_select(&perm_t, 0)?;
        let w_perm = Tensor::from_vec(weights, (n_assign, 1), dev)?;

        // one task per expert row block, so a 700-token expert cannot set the makespan
        let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
        for (e, &(beg, m)) in offsets.iter().enumerate() {
            let mut off = 0;
            while off < m {
                let len = EXPERT_ROW_BLOCK.min(m - off);
                tasks.push((e, beg + off, len));
                off += len;
            }
        }

        let chunks: Vec<Tensor> = tasks
            .par_iter()
            .map(|&(e, beg, m)| {
                let x_e = x_perm.narrow(0, beg, m)?;

                let gate = self.gate[e].forward(&x_e)?.broadcast_add(&self.gate_b[e])?;
                let up = self.up[e].forward(&x_e)?.broadcast_add(&self.up_b[e])?;

                let gate = gate.clamp(f32::NEG_INFINITY, SWIGLU_LIMIT as f32)?;
                let up = up.clamp(-SWIGLU_LIMIT as f32, SWIGLU_LIMIT as f32)?;

                let glu = (&gate * candle_nn::ops::sigmoid(&(&gate * SWIGLU_ALPHA)?)?)?;
                let act = ((up + 1.0)? * glu)?;

                let y = self.down[e].forward(&act)?.broadcast_add(&self.down_b[e])?;
                y.broadcast_mul(&w_perm.narrow(0, beg, m)?)
            })
            .collect::<Result<Vec<_>>>()?;

        let out = Tensor::zeros((b * n, h), DType::F32, dev)?.index_add(
            &perm_t,
            &Tensor::cat(&chunks, 0)?,
            0,
        )?;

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
    fn forward(&self, xs: &Tensor, mask: Option<&Tensor>, rotary: &Rotary) -> Result<Tensor> {
        let residual = xs;
        let xs = self.input_norm.forward(xs)?;
        let xs = (self.attn.forward(&xs, mask, rotary)? + residual)?;

        let residual = &xs;
        let normed = self.post_attn_norm.forward(&xs)?;
        self.moe.forward(&normed)? + residual
    }
}

pub struct GgufPrivacyFilter {
    embed: Tensor,
    layers: Vec<Layer>,
    norm: RmsNorm,
    score: QMatMul,
    score_b: Tensor,
    rotary: Rotary,
    /// half-window: the GGUF stores the full width, the mask wants an exclusive bound
    half_window: usize,
    n_layer: usize,
    labels: Vec<String>,
    device: Device,
}

impl GgufPrivacyFilter {
    pub fn load<P: AsRef<Path>>(path: P, max_pos: usize, dev: &Device) -> Result<Self> {
        let path = path.as_ref();
        let mut r = File::open(path)?;
        let ct = gguf_file::Content::read(&mut r)?;

        let arch = ct
            .metadata
            .get("general.architecture")
            .and_then(|v| v.to_string().ok().cloned())
            .unwrap_or_default();
        if arch != ARCH {
            candle_core::bail!("expected a {ARCH} gguf, found architecture {arch:?}");
        }

        let n_layer = meta_u32(&ct, "privacy-filter.block_count")? as usize;
        let n_head = meta_u32(&ct, "privacy-filter.attention.head_count")? as usize;
        let n_kv_head = meta_u32(&ct, "privacy-filter.attention.head_count_kv")? as usize;
        let head_dim = meta_u32(&ct, "privacy-filter.attention.key_length")? as usize;
        let top_k = meta_u32(&ct, "privacy-filter.expert_used_count")? as usize;
        let n_exp = meta_u32(&ct, "privacy-filter.expert_count")? as usize;
        let inter = meta_u32(&ct, "privacy-filter.expert_feed_forward_length")? as usize;
        let n_swa = meta_u32(&ct, "privacy-filter.attention.sliding_window")? as usize;
        let eps = f64::from(meta_f32(
            &ct,
            "privacy-filter.attention.layer_norm_rms_epsilon",
        )?);
        let base = f64::from(meta_f32(&ct, "privacy-filter.rope.freq_base")?);
        let attn_factor = f64::from(meta_f32(&ct, "privacy-filter.rope.scaling.attn_factor")?);

        let labels = match ct.metadata.get("privacy-filter.classifier.output_labels") {
            Some(gguf_file::Value::Array(vs)) => vs
                .iter()
                .map(|v| v.to_string().cloned().unwrap_or_default())
                .collect(),
            _ => candle_core::bail!("gguf has no classifier.output_labels"),
        };

        let freq_factors = dense(&ct, &mut r, "rope_freqs.weight", dev)?;
        let rotary = Rotary::new(head_dim, base, attn_factor, &freq_factors, max_pos, dev)?;

        // each worker gets its own file handle; the per-expert byte reads dominate the load
        let layers = (0..n_layer)
            .into_par_iter()
            .map(|i| -> Result<Layer> {
                let mut r = File::open(path)?;
                let p = format!("blk.{i}");

                let attn = Attention {
                    q: qmatmul(&ct, &mut r, &format!("{p}.attn_q.weight"), dev)?,
                    k: qmatmul(&ct, &mut r, &format!("{p}.attn_k.weight"), dev)?,
                    v: qmatmul(&ct, &mut r, &format!("{p}.attn_v.weight"), dev)?,
                    o: qmatmul(&ct, &mut r, &format!("{p}.attn_output.weight"), dev)?,
                    q_b: dense(&ct, &mut r, &format!("{p}.attn_q.bias"), dev)?,
                    k_b: dense(&ct, &mut r, &format!("{p}.attn_k.bias"), dev)?,
                    v_b: dense(&ct, &mut r, &format!("{p}.attn_v.bias"), dev)?,
                    o_b: dense(&ct, &mut r, &format!("{p}.attn_output.bias"), dev)?,
                    sinks: dense(&ct, &mut r, &format!("{p}.attn_sinks.weight"), dev)?,
                    n_head,
                    n_kv_head,
                    head_dim,
                    window: n_swa / 2,
                };

                let split = |t: Tensor| -> Result<Vec<Tensor>> {
                    (0..t.dim(0)?).map(|e| t.i(e)?.contiguous()).collect()
                };

                // f32/f16 experts go through the direct gemm kernel on cpu; only quantized
                // ones need the per-expert QMatMuls, which are far slower
                let dense_e = if dev.is_cpu() {
                    dense_experts(&ct, &mut r, &p, dev)?
                } else {
                    None
                };

                let quant = dense_e.is_none();
                let moe = Moe {
                    router: dense(&ct, &mut r, &format!("{p}.ffn_gate_inp.weight"), dev)?,
                    router_b: dense(&ct, &mut r, &format!("{p}.ffn_gate_inp.bias"), dev)?,
                    gate: if quant {
                        expert_qmatmuls(&ct, &mut r, &format!("{p}.ffn_gate_exps.weight"), dev)?
                    } else {
                        Vec::new()
                    },
                    up: if quant {
                        expert_qmatmuls(&ct, &mut r, &format!("{p}.ffn_up_exps.weight"), dev)?
                    } else {
                        Vec::new()
                    },
                    down: if quant {
                        expert_qmatmuls(&ct, &mut r, &format!("{p}.ffn_down_exps.weight"), dev)?
                    } else {
                        Vec::new()
                    },
                    gate_b: split(dense(&ct, &mut r, &format!("{p}.ffn_gate_exps.bias"), dev)?)?,
                    up_b: split(dense(&ct, &mut r, &format!("{p}.ffn_up_exps.bias"), dev)?)?,
                    down_b: split(dense(&ct, &mut r, &format!("{p}.ffn_down_exps.bias"), dev)?)?,
                    top_k,
                    inter,
                    n_exp,
                    dense: dense_e,
                };

                Ok(Layer {
                    attn,
                    moe,
                    input_norm: RmsNorm {
                        weight: dense(&ct, &mut r, &format!("{p}.attn_norm.weight"), dev)?,
                        eps,
                    },
                    post_attn_norm: RmsNorm {
                        weight: dense(
                            &ct,
                            &mut r,
                            &format!("{p}.post_attention_norm.weight"),
                            dev,
                        )?,
                        eps,
                    },
                })
            })
            .collect::<Result<Vec<_>>>()?;

        Ok(Self {
            embed: dense(&ct, &mut r, "token_embd.weight", dev)?,
            layers,
            norm: RmsNorm {
                weight: dense(&ct, &mut r, "output_norm.weight", dev)?,
                eps,
            },
            score: qmatmul(&ct, &mut r, "cls.output.weight", dev)?,
            score_b: dense(&ct, &mut r, "cls.output.bias", dev)?,
            rotary,
            half_window: n_swa / 2,
            n_layer,
            labels,
            device: dev.clone(),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    pub fn halo(&self) -> usize {
        self.n_layer * self.half_window
    }

    /// `input_ids` is `[1, n]`, returns per-token logits `[n, num_labels]`.
    pub fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let ids = input_ids.squeeze(0)?;
        let mut xs = self.embed.index_select(&ids, 0)?.unsqueeze(0)?;
        let n = xs.dim(1)?;

        // the cpu kernel derives the band from the row index; only the dense fallback needs a mask
        let mask = if xs.device().is_cpu() {
            None
        } else {
            // make_swa_mask keeps abs(i - j) < sliding_window, and the model wants <=
            let m = BidirectionalMasker.make_sliding_mask(
                input_ids,
                xs.dtype(),
                self.half_window + 1,
            )?;
            Some(m.reshape((1, 1, n, n))?)
        };

        for layer in &self.layers {
            xs = layer.forward(&xs, mask.as_ref(), &self.rotary)?;
        }

        let xs = self.norm.forward(&xs)?;
        self.score
            .forward(&xs)?
            .broadcast_add(&self.score_b)?
            .squeeze(0)
    }
}
