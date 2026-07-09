//! Detect and redact PII with openai/privacy-filter.
//!
//!   cargo run --release -p mistralrs-core --example privacy_filter -- \
//!       --model <hf-snapshot-dir> --prompt "Call Anna at 555-0143."
//!
//! Long documents are decoded in chunks: a token's receptive field is `n_layer` stacked
//! windows, so a chunk carrying that much halo on each side reproduces the full-document
//! logits for its core. Cores are disjoint, and one global Viterbi over the assembled logits
//! handles a span that crosses a core boundary.

use std::fs;
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use candle_nn::VarBuilder;
use tokenizers::Tokenizer;

use mistralrs_core::privacy_filter::{
    decode, log_softmax, redact, span_range, Config, GgufPrivacyFilter, PrivacyFilter, TagSet,
};

struct Args {
    model: PathBuf,
    gguf: Option<PathBuf>,
    text: String,
    budget: usize,
    cpu: bool,
    dump: Option<PathBuf>,
}

fn parse_args() -> Result<Args> {
    let mut model = None;
    let mut gguf = None;
    let mut prompt = None;
    let mut file = None;
    let mut budget = 3072usize;
    let mut cpu = false;
    let mut dump = None;

    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--model" | "-m" => model = it.next().map(PathBuf::from),
            "--gguf" => gguf = it.next().map(PathBuf::from),
            "--prompt" | "-p" => prompt = it.next(),
            "--file" | "-f" => file = it.next().map(PathBuf::from),
            "--budget" => budget = it.next().context("--budget needs a value")?.parse()?,
            "--cpu" => cpu = true,
            "--dump-logits" => dump = it.next().map(PathBuf::from),
            other => bail!("unknown argument: {other}"),
        }
    }

    let text = match (prompt, file) {
        (Some(p), None) => p,
        (None, Some(f)) => fs::read_to_string(f)?,
        _ => bail!("pass exactly one of --prompt or --file"),
    };

    Ok(Args {
        model: model.context("--model <hf-snapshot-dir> is required (holds the tokenizer)")?,
        gguf,
        text,
        budget,
        cpu,
        dump,
    })
}

enum Backend {
    Safetensors(PrivacyFilter),
    Gguf(GgufPrivacyFilter),
}

impl Backend {
    fn device(&self) -> &Device {
        match self {
            Self::Safetensors(m) => m.device(),
            Self::Gguf(m) => m.device(),
        }
    }

    fn forward(&self, ids: &Tensor) -> Result<Tensor> {
        Ok(match self {
            Self::Safetensors(m) => m.forward(ids)?,
            Self::Gguf(m) => m.forward(ids)?,
        })
    }

    fn labels(&self, cfg: &Config) -> Vec<String> {
        match self {
            Self::Safetensors(_) => cfg.labels(),
            Self::Gguf(m) => m.labels().to_vec(),
        }
    }
}

fn main() -> Result<()> {
    let args = parse_args()?;

    let device = if args.cpu {
        Device::Cpu
    } else {
        Device::cuda_if_available(0)?
    };

    let cfg: Config = serde_json::from_str(&fs::read_to_string(args.model.join("config.json"))?)?;
    let tokenizer =
        Tokenizer::from_file(args.model.join("tokenizer.json")).map_err(anyhow::Error::msg)?;

    // the HF tokenizer adds no special tokens for this model
    let encoding = tokenizer
        .encode(args.text.as_str(), false)
        .map_err(anyhow::Error::msg)?;
    let ids: Vec<u32> = encoding.get_ids().to_vec();
    let offsets: Vec<(usize, usize)> = encoding.get_offsets().to_vec();
    let n_tok = ids.len();

    if n_tok == 0 {
        bail!("empty prompt");
    }

    let (halo, core) = if n_tok <= args.budget {
        (0, n_tok)
    } else {
        let halo = cfg.halo();
        if args.budget <= 2 * halo {
            bail!(
                "--budget {} is too small, needs to exceed 2*{} for a document of {} tokens",
                args.budget,
                halo,
                n_tok
            );
        }
        (halo, args.budget - 2 * halo)
    };

    if halo > 0 {
        eprintln!("{n_tok} tokens, decoding in cores of {core} with a {halo} token halo");
    }

    let max_pos = core + 2 * halo;
    let model = match &args.gguf {
        Some(path) => Backend::Gguf(GgufPrivacyFilter::load(path, max_pos, &device)?),
        None => {
            let weights = args.model.join("model.safetensors");
            let vb =
                unsafe { VarBuilder::from_mmaped_safetensors(&[weights], DType::F32, &device)? };
            Backend::Safetensors(PrivacyFilter::new(&cfg, vb, max_pos)?)
        }
    };

    let labels = model.labels(&cfg);
    let n_lab = labels.len();
    let mut logp = vec![0f32; n_tok * n_lab];

    let mut beg = 0;
    while beg < n_tok {
        let end = (beg + core).min(n_tok);
        let lo = beg.saturating_sub(halo);
        let hi = (end + halo).min(n_tok);

        // rope is relative, so the chunk restarts its positions at 0
        let chunk = Tensor::new(&ids[lo..hi], model.device())?.unsqueeze(0)?;
        let out = model
            .forward(&chunk)?
            .to_dtype(DType::F32)?
            .to_vec2::<f32>()?;

        for i in beg..end {
            let row = &mut logp[i * n_lab..(i + 1) * n_lab];
            row.copy_from_slice(&out[i - lo]);
            log_softmax(row);
        }

        beg = end;
    }

    if let Some(path) = args.dump {
        // raw log-probs, for numerical comparison against the HF reference
        let json = serde_json::to_string(&logp)?;
        fs::write(path, json)?;
    }

    let ts = TagSet::new(&labels);
    let spans = decode(&logp, n_tok, &ts);

    println!("{}", args.text);
    if spans.is_empty() {
        println!("  (no PII detected)");
    }
    for sp in &spans {
        let (b, e) = span_range(sp, &offsets, &args.text);
        println!(
            "  {:<16} {:.4}  {}",
            ts.types[sp.ty],
            sp.score,
            &args.text[b..e]
        );
    }

    println!("\n  -> {}", redact(&spans, &offsets, &args.text, &ts));

    Ok(())
}
