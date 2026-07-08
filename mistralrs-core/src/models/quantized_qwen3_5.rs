#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use candle_core::quantized::QMatMul;
use candle_core::{DType, Device, Result, Tensor, D};
use candle_nn::{Embedding, Module};
use candle_core::quantized::GgmlDType;
use mistralrs_quant::{
    GgufMatMul, QuantMethod, QuantMethodConfig, QuantizedConfig, UnquantLinear,
};

use crate::attention::{AttentionMask, SdpaParams};
use crate::device_map::{DeviceMappedMask, DeviceMapper};
use crate::gdn::{
    GatedDeltaNet, GdnConfig, GdnDims, GdnInputProjection, GdnLayerCache, RmsNormGated,
};
use crate::gguf::Content;
use crate::layers::{CausalMaskConfig, CausalMasker, QRmsNorm, RotaryEmbedding, Sdpa};
use crate::layers_masker::PastKvLenCache;
use crate::paged_attention::{AttentionImplementation, PagedAttention};
use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
use crate::pipeline::{extract_logits, EitherCache, KvCache, NormalCache, RecurrentBatchKind};
use crate::utils::gguf_metadata::ContentMetadata;
use crate::utils::model_config as ModelConfig;
use crate::utils::progress::{new_multi_progress, NiceProgressBar};

const DEFAULT_MAX_SEQ_LEN: u32 = 4096;

// Qwen3.5 dense hybrid (gated-delta-net linear attention + periodic full attention).
// GGUF `general.architecture` == "qwen35". Reuses the shared GDN backend (see `crate::gdn`).

// GdnConfig-implementing view over the extracted GGUF hyperparameters.
struct GdnCfg {
    hidden_size: usize,
    rms_norm_eps: f64,
    conv_kernel: usize,
    key_head_dim: usize,
    value_head_dim: usize,
    num_key_heads: usize,
    num_value_heads: usize,
    no_quant: Option<QuantizedConfig>,
}

impl GdnConfig for GdnCfg {
    fn hidden_size(&self) -> usize {
        self.hidden_size
    }
    fn rms_norm_eps(&self) -> f64 {
        self.rms_norm_eps
    }
    fn linear_conv_kernel_dim(&self) -> usize {
        self.conv_kernel
    }
    fn linear_key_head_dim(&self) -> usize {
        self.key_head_dim
    }
    fn linear_value_head_dim(&self) -> usize {
        self.value_head_dim
    }
    fn linear_num_key_heads(&self) -> usize {
        self.num_key_heads
    }
    fn linear_num_value_heads(&self) -> usize {
        self.num_value_heads
    }
    fn quantization_config(&self) -> &Option<QuantizedConfig> {
        &self.no_quant
    }
}

struct Mlp {
    gate: Arc<dyn QuantMethod>,
    up: Arc<dyn QuantMethod>,
    down: Arc<dyn QuantMethod>,
}

impl Mlp {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        #[cfg(feature = "cuda")]
        if let Some(y) = mistralrs_quant::try_fused_quantized_gate_up(
            xs,
            self.gate.as_ref(),
            self.up.as_ref(),
            mistralrs_quant::GluActivationType::Silu,
        )? {
            return self.down.forward(&y);
        }
        let gate = self.gate.forward(xs)?;
        let up = self.up.forward(xs)?;
        let y = crate::ops::mul_and_act(&gate, &up, crate::layers::Activation::Silu)?;
        self.down.forward(&y)
    }
}

// candle's QTensor::indexed_moe_forward is CUDA-only; other devices dequantize-and-gather.
fn experts_moe_forward(w: &QMatMul, xs: &Tensor, indices: &Tensor) -> Result<Tensor> {
    if xs.device().is_cuda() {
        w.indexed_moe_forward(xs, indices)
    } else {
        mistralrs_quant::cpu_indexed_moe_forward(w, xs, indices)
    }
}

// Fused gate+up expert matvec + SiLU gating in one kernel (one input quantize, one launch,
// shared L2 residency of the quantized input). Falls back to two separate matvecs elsewhere.
fn gate_up_moe_forward(
    gate: &QMatMul,
    up: &QMatMul,
    xs: &Tensor,
    indices: &Tensor,
) -> Result<Tensor> {
    if xs.device().is_cuda() {
        if let (QMatMul::QTensor(g), QMatMul::QTensor(u)) = (gate, up) {
            if g.dtype() == GgmlDType::Iq4Xs && u.dtype() == GgmlDType::Iq4Xs {
                return gate.indexed_moe_forward_gate_up(up, xs, indices);
            }
        }
    }
    let gate_out = experts_moe_forward(gate, xs, indices)?;
    let up_out = experts_moe_forward(up, xs, indices)?;
    crate::ops::mul_and_act(&gate_out, &up_out, crate::layers::Activation::Silu)
}

struct SparseMoe {
    gate: QMatMul,
    gate_experts: QMatMul,
    up_experts: QMatMul,
    down_experts: QMatMul,
    num_experts_per_tok: usize,
    // Shared expert (dense, run for every token) and its sigmoid gate (weight: [hidden]).
    shared: Mlp,
    shared_gate: Tensor,
}

impl SparseMoe {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        let (batch, seq_len, hidden) = xs.dims3()?;
        let xs_flat = xs.reshape(((), hidden))?;
        let out_dtype = xs.dtype();

        let router_logits = self.gate.forward(&xs_flat.to_dtype(DType::F32)?)?;
        let topk = crate::ops::moe_router_topk(
            &router_logits,
            crate::ops::MoeRouterTopKConfig {
                top_k: self.num_experts_per_tok,
                score_function: crate::ops::MoeRouterScoreFunction::Softmax,
                selected_weight: crate::ops::MoeRouterSelectedWeight::Score,
                renormalize: true,
                norm_min: 0.0,
                output_scale: 1.0,
                logit_clip: None,
            },
            None,
            None,
        )?;
        let (scores, indices) = (topk.values, topk.indices);

        let num_tokens = xs_flat.dim(0)?;
        let routed = {
            let xs = xs_flat.reshape((num_tokens, 1, hidden))?;
            let activated = gate_up_moe_forward(&self.gate_experts, &self.up_experts, &xs, &indices)?;
            experts_moe_forward(&self.down_experts, &activated, &indices)?
        };
        let routed = routed
            .broadcast_mul(&scores.unsqueeze(D::Minus1)?)?
            .sum(D::Minus2)?
            .reshape((batch, seq_len, hidden))?
            .to_dtype(out_dtype)?;

        let shared_out = self.shared.forward(xs)?;
        let shared_logit = xs_flat.matmul(&self.shared_gate.reshape((hidden, 1))?)?;
        let shared_gate = candle_nn::ops::sigmoid(&shared_logit)?.reshape((batch, seq_len, 1))?;
        routed + shared_out.broadcast_mul(&shared_gate)?
    }
}

enum Ffn {
    Dense(Mlp),
    Moe(SparseMoe),
}

impl Ffn {
    fn forward(&self, xs: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(m) => m.forward(xs),
            Self::Moe(m) => m.forward(xs),
        }
    }
}

struct FullAttn {
    wq: Arc<dyn QuantMethod>,
    wk: Arc<dyn QuantMethod>,
    wv: Arc<dyn QuantMethod>,
    wo: Arc<dyn QuantMethod>,
    q_norm: QRmsNorm,
    k_norm: QRmsNorm,
    n_head: usize,
    n_kv_head: usize,
    head_dim: usize,
    rotary: Arc<RotaryEmbedding>,
    sdpa_params: SdpaParams,
    dtype: DType,
    paged_attn: Option<PagedAttention>,
}

impl FullAttn {
    fn forward(
        &self,
        x: &Tensor,
        mask: &AttentionMask,
        start_offsets: &[usize],
        kv_cache: &mut KvCache,
        metadata: Option<((Tensor, Tensor), &PagedAttentionInputMetadata)>,
    ) -> Result<Tensor> {
        let (b_sz, seq_len, _) = x.dims3()?;

        // wq outputs q and gate interleaved per head: [.., n_head, head_dim * 2].
        let q_gate = self.wq.forward(x)?;
        let k = self.wk.forward(x)?;
        let v = self.wv.forward(x)?;

        let q_gate = q_gate.reshape((b_sz, seq_len, self.n_head, self.head_dim * 2))?;
        let q = q_gate.narrow(D::Minus1, 0, self.head_dim)?;
        let gate = q_gate.narrow(D::Minus1, self.head_dim, self.head_dim)?;
        let gate = gate.reshape((b_sz, seq_len, self.n_head * self.head_dim))?;

        let q = q.transpose(1, 2)?.contiguous()?;
        let k = k
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;
        let v = v
            .reshape((b_sz, seq_len, self.n_kv_head, self.head_dim))?
            .transpose(1, 2)?;

        // Prefer the paged metadata's rope positions: under CUDA-graph capture these come from a
        // stable pre-allocated buffer refreshed between replays, avoiding a per-step H2D sync.
        let positions = match metadata
            .as_ref()
            .and_then(|(_, m)| m.rope_positions.as_ref())
            .and_then(|map| map.get(&q.device().location()))
        {
            Some(p) => p.clone(),
            None => crate::pipeline::text_positions_tensor(start_offsets, seq_len, q.device())?,
        };
        let (q, k) = self.rotary.forward_qk_norm(
            &q,
            &k,
            self.q_norm.weight(),
            self.k_norm.weight(),
            self.q_norm.eps(),
            self.k_norm.eps(),
            &positions,
        )?;

        let (q, k, v) = (
            q.to_dtype(self.dtype)?,
            k.to_dtype(self.dtype)?,
            v.to_dtype(self.dtype)?,
        );

        let y = match &self.paged_attn {
            Some(paged_attn) => {
                let ((key_cache, value_cache), input_metadata) = metadata.unwrap();
                paged_attn.forward(
                    &q,
                    &k,
                    &v,
                    mask,
                    Some(key_cache),
                    Some(value_cache),
                    input_metadata,
                    &self.sdpa_params,
                    None,
                )?
            }
            None => {
                let (k, v) = kv_cache.append(&k, &v)?;
                Sdpa.run_attention(&q, &k, &v, mask, None, &self.sdpa_params)?
            }
        };

        let y = if mask.is_custom() {
            y.transpose(1, 2)?.reshape((b_sz, seq_len, ()))?
        } else {
            y.reshape((b_sz, seq_len, ()))?
        };

        // Output gate: y * sigmoid(gate).
        let gate = candle_nn::ops::sigmoid(&gate.to_dtype(y.dtype())?)?;
        let y = y.broadcast_mul(&gate)?;

        self.wo.forward(&y.to_dtype(x.dtype())?)
    }
}

enum Mixer {
    Full(FullAttn),
    Linear(GatedDeltaNet),
}

struct DecoderLayer {
    input_norm: QRmsNorm,
    post_norm: QRmsNorm,
    mixer: Mixer,
    ffn: Ffn,
}

pub struct ModelWeights {
    tok_embeddings: Embedding,
    layers: Vec<DecoderLayer>,
    norm: QRmsNorm,
    output: Arc<dyn QuantMethod>,
    pub device: Device,
    pub cache: EitherCache,
    // One recurrent (conv + state) cache per linear-attention layer; `None` for full-attention layers.
    gdn_caches: Vec<Option<Mutex<GdnLayerCache>>>,
    pub max_seq_len: usize,
    mapper: Option<Box<dyn DeviceMapper + Send + Sync>>,
    dtype: DType,
}

pub(crate) struct PropsGGUF {
    pub head_count: usize,
    pub head_count_kv: usize,
    pub block_count: usize,
    pub embedding_length: usize,
    pub rms_norm_eps: f32,
    pub max_seq_len: usize,
    pub rope_freq_base: f32,
    pub key_length: usize,
    pub value_length: usize,
    pub rope_dim: usize,
    pub full_attention_interval: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_state_size: usize,
    pub ssm_group_count: usize,
    pub ssm_time_step_rank: usize,
    pub ssm_inner_size: usize,
    // Present for `qwen35moe` only; `None` for the dense `qwen35`.
    pub expert_used_count: Option<usize>,
}

fn verify_arch(
    metadata: &HashMap<String, candle_core::quantized::gguf_file::Value>,
) -> Result<String> {
    use crate::utils::gguf_metadata::TryValueInto;
    let actual_arch: String = metadata
        .get("general.architecture")
        .cloned()
        .try_value_into()?;
    if actual_arch != "qwen35" && actual_arch != "qwen35moe" {
        candle_core::bail!("Expected `qwen35`/`qwen35moe` architecture, got `{actual_arch}`.");
    }
    Ok(actual_arch)
}

impl TryFrom<ContentMetadata<'_>> for PropsGGUF {
    type Error = anyhow::Error;

    fn try_from(c: ContentMetadata) -> std::result::Result<Self, Self::Error> {
        let required = [
            "attention.head_count",
            "attention.head_count_kv",
            "block_count",
            "embedding_length",
            "attention.layer_norm_rms_epsilon",
            "ssm.conv_kernel",
            "ssm.state_size",
            "ssm.group_count",
            "ssm.time_step_rank",
            "ssm.inner_size",
        ];
        c.has_required_keys(&required)?;

        let embed_len = c.get_value::<u32>("embedding_length")? as usize;
        let head_count = c.get_value::<u32>("attention.head_count")? as usize;

        let props = Self {
            head_count,
            head_count_kv: c.get_value::<u32>("attention.head_count_kv")? as usize,
            block_count: c.get_value::<u32>("block_count")? as usize,
            embedding_length: embed_len,
            rms_norm_eps: c.get_value("attention.layer_norm_rms_epsilon")?,
            max_seq_len: c
                .get_value::<u64>("context_length")
                .ok()
                .unwrap_or(DEFAULT_MAX_SEQ_LEN as u64) as usize,
            rope_freq_base: c.get_value("rope.freq_base").ok().unwrap_or(10_000_f32),
            key_length: c
                .get_value::<u32>("attention.key_length")
                .ok()
                .map(|x| x as usize)
                .unwrap_or(embed_len / head_count),
            value_length: c
                .get_value::<u32>("attention.value_length")
                .ok()
                .map(|x| x as usize)
                .unwrap_or(embed_len / head_count),
            rope_dim: c
                .get_value::<u32>("rope.dimension_count")
                .ok()
                .map(|x| x as usize)
                .unwrap_or(embed_len / head_count),
            full_attention_interval: c
                .get_value::<u32>("full_attention_interval")
                .ok()
                .map(|x| x as usize)
                .unwrap_or(4),
            ssm_conv_kernel: c.get_value::<u32>("ssm.conv_kernel")? as usize,
            ssm_state_size: c.get_value::<u32>("ssm.state_size")? as usize,
            ssm_group_count: c.get_value::<u32>("ssm.group_count")? as usize,
            ssm_time_step_rank: c.get_value::<u32>("ssm.time_step_rank")? as usize,
            ssm_inner_size: c.get_value::<u32>("ssm.inner_size")? as usize,
            expert_used_count: c.get_value::<u32>("expert_used_count").ok().map(|x| x as usize),
        };

        Ok(props)
    }
}

fn gguf_matmul(q: candle_core::quantized::QTensor) -> Result<Arc<dyn QuantMethod>> {
    Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
        q_weight: Arc::new(q),
        b: None,
    })?))
}

// The GDN ssm_beta/ssm_alpha projections ship as F32 in the GGUF, so candle runs them as a
// cublas GEMV (dot_kernel + reduce_1Block = 2 kernels each). Requantize to Q8_0 at load so they
// take the fast mmvq path and can share one input-quantize via try_fused_quantized_pair. Q8_0 is
// 8-bit with per-block scale; these feed the recurrence gate/decay (A_log itself stays F32).
fn gguf_matmul_q8_0(
    q: candle_core::quantized::QTensor,
    device: &Device,
) -> Result<Arc<dyn QuantMethod>> {
    let w = q.dequantize(device)?.to_dtype(DType::F32)?;
    let qw = candle_core::quantized::QTensor::quantize(&w, GgmlDType::Q8_0)?;
    gguf_matmul(qw)
}

// i-quant (IQ4_XS/IQ3_S) tensors have no plain (non-MoE) CUDA matmul kernel, so dequantize
// them to `dtype` at load and run as a dense linear. Used for the small GDN attn_qkv/attn_gate
// projections; the (large) MoE experts stay quantized via the indexed-moe kernel.
fn gguf_matmul_dense_if_iquant(
    q: candle_core::quantized::QTensor,
    device: &Device,
    dtype: DType,
) -> Result<Arc<dyn QuantMethod>> {
    // Set to true to force-dequantize i-quant weights to F16 (fallback if the plain
    // i-quant CUDA matmul kernels are unavailable). Normally the kernels handle them.
    const FORCE_DEQUANT_IQUANT: bool = false;
    if FORCE_DEQUANT_IQUANT && matches!(q.dtype(), GgmlDType::Iq4Xs | GgmlDType::Iq3S) {
        let w = q.dequantize(device)?.to_dtype(dtype)?;
        Ok(Arc::new(UnquantLinear::new(QuantMethodConfig::Unquantized(
            candle_nn::Linear::new(w, None),
        ))?))
    } else {
        let _ = (device, dtype);
        gguf_matmul(q)
    }
}

impl ModelConfig::FromGGUF for ModelWeights {
    fn from_gguf<R: std::io::Seek + std::io::Read>(
        mut ct: Content<'_, R>,
        device: &Device,
        mapper: Box<dyn DeviceMapper + Send + Sync>,
        attention_mechanism: AttentionImplementation,
        dtype: DType,
    ) -> Result<Self> {
        let meta = ct.get_metadata();
        let actual_arch = verify_arch(meta)?;
        let metadata = ContentMetadata {
            path_prefix: &actual_arch,
            metadata: meta,
        };
        let props = PropsGGUF::try_from(metadata).or_else(|err| candle_core::bail!("{err}"))?;

        let PropsGGUF {
            head_count,
            head_count_kv,
            block_count,
            embedding_length,
            rms_norm_eps,
            max_seq_len,
            rope_freq_base,
            key_length,
            value_length,
            rope_dim,
            full_attention_interval,
            ssm_conv_kernel,
            ssm_state_size,
            ssm_group_count,
            ssm_time_step_rank,
            ssm_inner_size,
            expert_used_count,
        } = props;

        if key_length != value_length {
            candle_core::bail!(
                "Expected key_length == value_length, got {key_length} != {value_length}"
            );
        }
        let head_dim = key_length;

        let gdn_cfg = GdnCfg {
            hidden_size: embedding_length,
            rms_norm_eps: rms_norm_eps as f64,
            conv_kernel: ssm_conv_kernel,
            key_head_dim: ssm_state_size,
            value_head_dim: ssm_inner_size / ssm_time_step_rank,
            num_key_heads: ssm_group_count,
            num_value_heads: ssm_time_step_rank,
            no_quant: None,
        };
        let dims = GdnDims::new(&gdn_cfg);

        let tok_embeddings = ct.tensor("token_embd.weight", device)?;
        let tok_embeddings = tok_embeddings.dequantize(device)?;
        let norm = QRmsNorm::new(ct.tensor("output_norm.weight", device)?, rms_norm_eps)?;
        let output = if ct.has_tensor("output.weight") {
            ct.tensor("output.weight", device)?
        } else {
            ct.tensor("token_embd.weight", device)?
        };

        // Layer `i` is full attention iff (i + 1) % full_attention_interval == 0.
        let is_full = |i: usize| (i + 1) % full_attention_interval == 0;

        let mut ropes = HashMap::new();
        for layer_idx in 0..block_count {
            if is_full(layer_idx) {
                let device = mapper.device_for(layer_idx, false).unwrap_or(device);
                ropes.entry(device.location()).or_insert_with(|| {
                    Arc::new(
                        RotaryEmbedding::new_partial(
                            rope_freq_base,
                            rope_dim,
                            max_seq_len,
                            device,
                            true,
                            DType::F32,
                        )
                        .expect("Failed to create RoPE"),
                    )
                });
            }
        }

        let mut layers = Vec::with_capacity(block_count);
        let mut gdn_caches: Vec<Option<Mutex<GdnLayerCache>>> = Vec::with_capacity(block_count);

        for layer_idx in NiceProgressBar::<_, 'b'>(
            0..block_count,
            "Loading repeating layers",
            &new_multi_progress(),
        ) {
            let prefix = format!("blk.{layer_idx}");
            let device = mapper.device_for(layer_idx, false).unwrap_or(device);

            let input_norm = QRmsNorm::new(
                ct.tensor(&format!("{prefix}.attn_norm.weight"), device)?,
                rms_norm_eps,
            )?;
            let post_norm = QRmsNorm::new(
                ct.tensor(&format!("{prefix}.post_attention_norm.weight"), device)?,
                rms_norm_eps,
            )?;

            let ffn = if let Some(num_experts_per_tok) = expert_used_count {
                // qwen35moe: fused routed experts + a gated shared expert (every layer).
                // Shared expert / FFN run on the F32 residual stream.
                let shared = Mlp {
                    gate: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.ffn_gate_shexp.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    up: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.ffn_up_shexp.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    down: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.ffn_down_shexp.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                };
                let shared_gate = ct
                    .tensor(&format!("{prefix}.ffn_gate_inp_shexp.weight"), device)?
                    .dequantize(device)?;
                Ffn::Moe(SparseMoe {
                    gate: QMatMul::from_qtensor(
                        ct.tensor(&format!("{prefix}.ffn_gate_inp.weight"), device)?,
                    )?,
                    gate_experts: QMatMul::from_qtensor(
                        ct.tensor(&format!("{prefix}.ffn_gate_exps.weight"), device)?,
                    )?,
                    up_experts: QMatMul::from_qtensor(
                        ct.tensor(&format!("{prefix}.ffn_up_exps.weight"), device)?,
                    )?,
                    down_experts: QMatMul::from_qtensor(
                        ct.tensor(&format!("{prefix}.ffn_down_exps.weight"), device)?,
                    )?,
                    num_experts_per_tok,
                    shared,
                    shared_gate,
                })
            } else {
                Ffn::Dense(Mlp {
                    gate: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.ffn_gate.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    up: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.ffn_up.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    down: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.ffn_down.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                })
            };

            let (mixer, gdn_cache) = if is_full(layer_idx) {
                let rotary = ropes
                    .get(&device.location())
                    .expect("No RoPE for device location!")
                    .clone();
                // Full attention runs on the F32 residual stream.
                let attn = FullAttn {
                    wq: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.attn_q.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    wk: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.attn_k.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    wv: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.attn_v.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    wo: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.attn_output.weight"), device)?,
                        device,
                        DType::F32,
                    )?,
                    q_norm: QRmsNorm::new(
                        ct.tensor(&format!("{prefix}.attn_q_norm.weight"), device)?,
                        rms_norm_eps,
                    )?,
                    k_norm: QRmsNorm::new(
                        ct.tensor(&format!("{prefix}.attn_k_norm.weight"), device)?,
                        rms_norm_eps,
                    )?,
                    n_head: head_count,
                    n_kv_head: head_count_kv,
                    head_dim,
                    rotary,
                    sdpa_params: SdpaParams {
                        n_kv_groups: head_count / head_count_kv,
                        softcap: None,
                        softmax_scale: 1.0 / (head_dim as f32).sqrt(),
                        sliding_window: None,
                        sinks: None,
                    },
                    dtype,
                    paged_attn: match &attention_mechanism {
                        AttentionImplementation::Eager => None,
                        AttentionImplementation::PagedAttention => {
                            Some(PagedAttention::new(head_dim, device, None)?)
                        }
                    },
                };
                (Mixer::Full(attn), None)
            } else {
                let input_proj = GdnInputProjection::Split {
                    in_proj_qkv: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.attn_qkv.weight"), device)?,
                        device,
                        dtype,
                    )?,
                    in_proj_z: gguf_matmul_dense_if_iquant(
                        ct.tensor(&format!("{prefix}.attn_gate.weight"), device)?,
                        device,
                        dtype,
                    )?,
                    in_proj_b: gguf_matmul_q8_0(
                        ct.tensor(&format!("{prefix}.ssm_beta.weight"), device)?,
                        device,
                    )?,
                    in_proj_a: gguf_matmul_q8_0(
                        ct.tensor(&format!("{prefix}.ssm_alpha.weight"), device)?,
                        device,
                    )?,
                };

                // Keep the GDN aux tensors in F32: the CUDA gating/conv/norm kernels cast them to
                // F32 internally anyway, and rounding A_log (the recurrent decay gate) to 16-bit
                // compounds badly through the delta-net recurrence (garbled output).
                // GDN runs F32-native, so store the conv weight in F32 to match the F32 conv kernel
                // (no per-step weight cast).
                let conv1d_weight = ct
                    .tensor(&format!("{prefix}.ssm_conv1d.weight"), device)?
                    .dequantize(device)?
                    .reshape((dims.conv_dim, 1, dims.conv_kernel_size))?
                    .to_dtype(DType::F32)?;
                let dt_bias = ct
                    .tensor(&format!("{prefix}.ssm_dt.bias"), device)?
                    .dequantize(device)?;
                // GGUF stores `ssm_a` as -exp(A_log); the GDN backend wants raw A_log.
                let a_log = ct
                    .tensor(&format!("{prefix}.ssm_a"), device)?
                    .dequantize(device)?
                    .neg()?
                    .log()?;
                // Store ssm_norm in F32 so RmsNormGated hits its fused CUDA kernel (needs
                // weight.dtype == x.dtype; the GDN stream is now F32).
                let ssm_norm = ct
                    .tensor(&format!("{prefix}.ssm_norm.weight"), device)?
                    .dequantize(device)?
                    .to_dtype(DType::F32)?;
                let norm = RmsNormGated::from_weight(ssm_norm, rms_norm_eps as f64);
                // ssm_out consumes the F32 GDN output.
                let out_proj = gguf_matmul_dense_if_iquant(
                    ct.tensor(&format!("{prefix}.ssm_out.weight"), device)?,
                    device,
                    DType::F32,
                )?;

                let gdn = GatedDeltaNet::from_parts(
                    input_proj,
                    conv1d_weight,
                    dt_bias,
                    a_log,
                    norm,
                    out_proj,
                    dims,
                );
                // GDN now runs F32-native (kernels have f32 arms), so the conv/recurrent state
                // caches are F32 to avoid per-step bf16<->f32 casts around the recurrence.
                let cache = GdnLayerCache::new(&gdn_cfg, DType::F32, device)?;
                (Mixer::Linear(gdn), Some(Mutex::new(cache)))
            };

            layers.push(DecoderLayer {
                input_norm,
                post_norm,
                mixer,
                ffn,
            });
            gdn_caches.push(gdn_cache);
        }

        Ok(Self {
            tok_embeddings: Embedding::new(tok_embeddings, embedding_length),
            layers,
            norm,
            output: gguf_matmul_dense_if_iquant(output, device, DType::F32)?,
            device: device.clone(),
            cache: EitherCache::Normal(NormalCache::new(block_count, max_seq_len)),
            gdn_caches,
            max_seq_len,
            mapper: Some(mapper),
            dtype,
        })
    }
}

impl ModelWeights {
    pub fn forward(
        &self,
        input_ids: &Tensor,
        start_offsets: &[usize],
        context_lens: Vec<(usize, usize)>,
        batch_kind: RecurrentBatchKind,
        paged_attn_meta: Option<(Vec<(Tensor, Tensor)>, &PagedAttentionInputMetadata)>,
    ) -> Result<Tensor> {
        let (b_sz, _) = input_ids.dims2()?;
        if b_sz != 1 {
            candle_core::bail!(
                "Qwen3.5 (qwen35) GGUF currently supports batch size 1; got {b_sz}. Run a single sequence at a time."
            );
        }

        // Fresh sequence: reset recurrent (conv + state) caches so prefill starts from zero state.
        if start_offsets.iter().all(|&o| o == 0) {
            for cache in self.gdn_caches.iter().flatten() {
                cache.lock().unwrap().reset()?;
            }
        }

        let mut layer_in = self.tok_embeddings.forward(input_ids)?;
        let cache = &mut self.cache.normal().0;
        let mask = CausalMasker.make_causal_mask(
            input_ids,
            paged_attn_meta
                .as_ref()
                .map(|(_, _)| &start_offsets as &dyn PastKvLenCache)
                .unwrap_or(cache as &dyn PastKvLenCache),
            self.dtype,
            &CausalMaskConfig::default(),
        )?;
        // PagedAttention prompt chunking: no mask past the first chunk.
        let mask = if paged_attn_meta
            .as_ref()
            .map(|(_, meta)| meta.is_first_prompt_chunk)
            .unwrap_or(true)
        {
            mask
        } else {
            AttentionMask::None
        };
        let mask = if let Some(ref mapper) = self.mapper {
            DeviceMappedMask::new(mask, &**mapper)?
        } else {
            DeviceMappedMask::from_single(mask)
        };

        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(ref mapper) = self.mapper {
                layer_in = mapper.map(layer_in, i)?;
            }
            let residual = &layer_in;
            // Residual stream stays F32 (QRmsNorm dequantizes its weight to F32, and candle's
            // CUDA rms_norm requires x and weight to share a dtype). We drop to the model dtype
            // only inside the mixers, where the GDN/attention CUDA kernels need f16/bf16.
            let x = layer.input_norm.forward(&layer_in)?;
            let x = match &layer.mixer {
                Mixer::Full(attn) => attn.forward(
                    &x,
                    &mask.get(x.device()),
                    start_offsets,
                    &mut cache[i],
                    paged_attn_meta
                        .as_ref()
                        .map(|(kv_cache, meta)| (kv_cache[i].clone(), *meta)),
                )?,
                Mixer::Linear(gdn) => {
                    let mut gdn_cache = self.gdn_caches[i]
                        .as_ref()
                        .expect("linear layer must have a recurrent cache")
                        .lock()
                        .unwrap();
                    // Feed the GDN mixer the F32 residual directly: its backend already computes in
                    // F32 internally, so a bf16 boundary just adds a cast storm (in, out, and every
                    // internal to_dtype(F32)). Staying F32 makes those conversions no-ops.
                    gdn.forward(&x, &mut gdn_cache, batch_kind)?
                }
            };
            let x = (x + residual)?;

            let residual = &x;
            let normed = layer.post_norm.forward(&x)?;
            let ffn_out = layer.ffn.forward(&normed)?;
            layer_in = (ffn_out + residual)?;
        }

        let x = layer_in.to_device(&self.device)?;
        let x = self.norm.forward(&x)?;
        let x = extract_logits(&x, context_lens)?;
        self.output.forward(&x.contiguous()?)
    }
}
