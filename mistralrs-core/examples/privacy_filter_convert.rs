//! Converts an openai/privacy-filter safetensors checkpoint into the GGUF the
//! `GgufPrivacyFilter` loader reads, quantizing on the way. Pure Rust, no torch: it mirrors the
//! layout `model.rs` loads from safetensors onto the `[out, in]` layout `gguf.rs` expects.
//!
//!   cargo run --release -p mistralrs-core --example privacy_filter_convert -- \
//!       --model ~/models/privacy-filter --out ~/models/privacy-filter/model-q4_0.gguf --quant q4_0
//!
//! `--quant` sets the dtype for the big matmul weights (attention, experts, classifier). Norms,
//! biases, the router, the sinks and the baked rope ramp stay f32; token embeddings stay f16.
//! Block-32 quants (f16, q8_0, q4_0, q5_0) are valid here; the K-quants are not, since the 640
//! in-dims are not a multiple of 256.

use std::path::PathBuf;

use anyhow::{bail, Result};
use candle_core::quantized::{gguf_file, GgmlDType, QTensor};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use clap::Parser;

use mistralrs_core::privacy_filter::Config;

const ARCH: &str = "privacy-filter";

#[derive(Parser)]
#[command(about = "Convert openai/privacy-filter safetensors to GGUF", long_about = None)]
struct Args {
    /// Directory holding config.json and model.safetensors
    #[arg(short = 'm', long = "model", value_name = "HF_SNAPSHOT_DIR")]
    model_dir: PathBuf,

    /// GGUF file to write
    #[arg(short, long)]
    out: PathBuf,

    /// Quant for the big matmul weights: f16, q8_0, q4_0, or q5_0
    #[arg(long, default_value = "q4_0")]
    quant: String,

    /// Quant for the token embeddings (default f16). Use q8_0 or q4_0 for a smaller mobile download.
    #[arg(long, default_value = "f16")]
    embed_quant: String,
}

fn parse_quant(s: &str) -> Result<GgmlDType> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "f16" => GgmlDType::F16,
        "f32" => GgmlDType::F32,
        "q8_0" => GgmlDType::Q8_0,
        "q5_0" => GgmlDType::Q5_0,
        "q4_0" => GgmlDType::Q4_0,
        other => bail!("unknown --quant {other}, use f16|q8_0|q5_0|q4_0"),
    })
}

/// `rope_freqs` bakes the YaRN ramp so ggml's `theta = pos * inv_extrap / freq_factor` reproduces
/// this model's `truncate: false` interpolation. Computed with the exact formula from `model.rs`.
fn rope_freqs(cfg: &Config) -> (Vec<f32>, f32) {
    let rope = &cfg.rope_parameters;
    let dim = cfg.head_dim as f64;
    let base = rope.rope_theta;

    let corr = |num_rot: f64| -> f64 {
        (dim * (rope.original_max_position_embeddings as f64
            / (num_rot * 2.0 * std::f64::consts::PI))
            .ln())
            / (2.0 * base.ln())
    };

    let mut low = corr(rope.beta_fast);
    let mut high = corr(rope.beta_slow);
    if rope.truncate {
        low = low.floor();
        high = high.ceil();
    }
    low = low.max(0.0);
    high = high.min(dim - 1.0);
    let range = if (high - low).abs() < 0.001 {
        0.001
    } else {
        high - low
    };

    let half = cfg.head_dim / 2;
    let freqs = (0..half)
        .map(|i| {
            let extrap = 1.0 / base.powf((2 * i) as f64 / dim);
            let interp = extrap / rope.factor;
            let ramp = ((i as f64 - low) / range).clamp(0.0, 1.0);
            let inv_freq = interp * ramp + extrap * (1.0 - ramp);
            (extrap / inv_freq) as f32
        })
        .collect();

    let attn_factor = (0.1 * rope.factor.ln() + 1.0) as f32;
    (freqs, attn_factor)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let wq = parse_quant(&args.quant)?;
    let embed_q = parse_quant(&args.embed_quant)?;

    let cfg: Config = serde_json::from_str(&std::fs::read_to_string(
        args.model_dir.join("config.json"),
    )?)?;

    let dev = Device::Cpu;
    let st = args.model_dir.join("model.safetensors");
    let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[st], DType::F32, &dev)? };

    let (h, i, ne) = (
        cfg.hidden_size,
        cfg.intermediate_size,
        cfg.num_local_experts,
    );
    let (nh, nkv, hd) = (
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
    );

    let mut tensors: Vec<(String, QTensor)> = Vec::new();
    let mut push = |name: String, t: &Tensor, dt: GgmlDType| -> Result<()> {
        let qt = QTensor::quantize(&t.to_dtype(DType::F32)?.contiguous()?, dt)?;
        tensors.push((name, qt));
        Ok(())
    };

    // globals
    push(
        "token_embd.weight".into(),
        &vb.get((cfg.vocab_size, h), "model.embed_tokens.weight")?,
        embed_q,
    )?;
    push(
        "output_norm.weight".into(),
        &vb.get(h, "model.norm.weight")?,
        GgmlDType::F32,
    )?;
    push(
        "cls.output.weight".into(),
        &vb.get((cfg.num_labels(), h), "score.weight")?,
        wq,
    )?;
    push(
        "cls.output.bias".into(),
        &vb.get(cfg.num_labels(), "score.bias")?,
        GgmlDType::F32,
    )?;

    let (freqs, attn_factor) = rope_freqs(&cfg);
    push(
        "rope_freqs.weight".into(),
        &Tensor::from_vec(freqs, cfg.head_dim / 2, &dev)?,
        GgmlDType::F32,
    )?;

    for l in 0..cfg.num_hidden_layers {
        let s = format!("model.layers.{l}");
        let d = format!("blk.{l}");
        let f32 = GgmlDType::F32;

        // attention: same [out, in] layout as the loader wants, no transpose
        for (proj, out) in [
            ("q_proj", nh * hd),
            ("k_proj", nkv * hd),
            ("v_proj", nkv * hd),
        ] {
            let g = if proj == "q_proj" {
                "attn_q"
            } else if proj == "k_proj" {
                "attn_k"
            } else {
                "attn_v"
            };
            push(
                format!("{d}.{g}.weight"),
                &vb.get((out, h), &format!("{s}.self_attn.{proj}.weight"))?,
                wq,
            )?;
            push(
                format!("{d}.{g}.bias"),
                &vb.get(out, &format!("{s}.self_attn.{proj}.bias"))?,
                f32,
            )?;
        }
        push(
            format!("{d}.attn_output.weight"),
            &vb.get((h, nh * hd), &format!("{s}.self_attn.o_proj.weight"))?,
            wq,
        )?;
        push(
            format!("{d}.attn_output.bias"),
            &vb.get(h, &format!("{s}.self_attn.o_proj.bias"))?,
            f32,
        )?;
        push(
            format!("{d}.attn_sinks.weight"),
            &vb.get(nh, &format!("{s}.self_attn.sinks"))?,
            f32,
        )?;

        push(
            format!("{d}.attn_norm.weight"),
            &vb.get(h, &format!("{s}.input_layernorm.weight"))?,
            f32,
        )?;
        push(
            format!("{d}.post_attention_norm.weight"),
            &vb.get(h, &format!("{s}.post_attention_layernorm.weight"))?,
            f32,
        )?;

        // router
        push(
            format!("{d}.ffn_gate_inp.weight"),
            &vb.get((ne, h), &format!("{s}.mlp.router.weight"))?,
            f32,
        )?;
        push(
            format!("{d}.ffn_gate_inp.bias"),
            &vb.get(ne, &format!("{s}.mlp.router.bias"))?,
            f32,
        )?;

        // experts: safetensors keeps them transposed ([n_exp, in, out]) with gate|up concatenated;
        // the loader wants [n_exp, out, in] split into gate / up
        let gate_up = vb.get((ne, h, 2 * i), &format!("{s}.mlp.experts.gate_up_proj"))?;
        let gate = gate_up.narrow(2, 0, i)?.transpose(1, 2)?;
        let up = gate_up.narrow(2, i, i)?.transpose(1, 2)?;
        push(format!("{d}.ffn_gate_exps.weight"), &gate, wq)?;
        push(format!("{d}.ffn_up_exps.weight"), &up, wq)?;

        let down = vb
            .get((ne, i, h), &format!("{s}.mlp.experts.down_proj"))?
            .transpose(1, 2)?;
        push(format!("{d}.ffn_down_exps.weight"), &down, wq)?;

        let gu_b = vb.get((ne, 2 * i), &format!("{s}.mlp.experts.gate_up_proj_bias"))?;
        push(
            format!("{d}.ffn_gate_exps.bias"),
            &gu_b.narrow(1, 0, i)?,
            f32,
        )?;
        push(format!("{d}.ffn_up_exps.bias"), &gu_b.narrow(1, i, i)?, f32)?;
        push(
            format!("{d}.ffn_down_exps.bias"),
            &vb.get((ne, h), &format!("{s}.mlp.experts.down_proj_bias"))?,
            f32,
        )?;
    }

    let labels = cfg.labels();
    let label_vals: Vec<gguf_file::Value> = labels
        .iter()
        .map(|s| gguf_file::Value::String(s.clone()))
        .collect();

    use gguf_file::Value;
    let n_swa = 2 * cfg.sliding_window;
    let md: Vec<(&str, Value)> = vec![
        ("general.architecture", Value::String(ARCH.into())),
        ("general.name", Value::String("privacy-filter".into())),
        (
            "privacy-filter.block_count",
            Value::U32(cfg.num_hidden_layers as u32),
        ),
        ("privacy-filter.attention.head_count", Value::U32(nh as u32)),
        (
            "privacy-filter.attention.head_count_kv",
            Value::U32(nkv as u32),
        ),
        ("privacy-filter.attention.key_length", Value::U32(hd as u32)),
        (
            "privacy-filter.expert_used_count",
            Value::U32(cfg.num_experts_per_tok as u32),
        ),
        ("privacy-filter.expert_count", Value::U32(ne as u32)),
        (
            "privacy-filter.expert_feed_forward_length",
            Value::U32(i as u32),
        ),
        (
            "privacy-filter.attention.sliding_window",
            Value::U32(n_swa as u32),
        ),
        (
            "privacy-filter.attention.layer_norm_rms_epsilon",
            Value::F32(cfg.rms_norm_eps as f32),
        ),
        (
            "privacy-filter.rope.freq_base",
            Value::F32(cfg.rope_parameters.rope_theta as f32),
        ),
        (
            "privacy-filter.rope.scaling.attn_factor",
            Value::F32(attn_factor),
        ),
        (
            "privacy-filter.classifier.output_labels",
            Value::Array(label_vals),
        ),
    ];

    let md_refs: Vec<(&str, &Value)> = md.iter().map(|(k, v)| (*k, v)).collect();
    let t_refs: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();

    let mut f = std::fs::File::create(&args.out)?;
    gguf_file::write(&mut f, &md_refs, &t_refs)?;

    let bytes = std::fs::metadata(&args.out)?.len();
    eprintln!(
        "wrote {} ({} tensors, {:.0} MB) at quant {} / embed {}",
        args.out.display(),
        tensors.len(),
        bytes as f64 / 1e6,
        args.quant,
        args.embed_quant,
    );
    Ok(())
}
