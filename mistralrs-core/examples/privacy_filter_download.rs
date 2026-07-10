//! Downloads the openai/privacy-filter checkpoint into a plain directory, ready to hand to
//! `--model` in the privacy_filter and privacy_filter_server examples.
//!
//!   cargo run --release -p mistralrs-core --example privacy_filter_download -- \
//!       --dest ~/models/privacy-filter
//!
//! Set HF_TOKEN for gated or private repos, and HF_HOME to move the download cache. Files that
//! are already present with the expected size are left alone, so a re-run resumes rather than
//! refetching the 2.8G of weights.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use clap::Parser;
use hf_hub::{api::sync::ApiBuilder, Repo, RepoType};

const REPO: &str = "openai/privacy-filter";

/// Everything the examples load: config.json and tokenizer.json are read directly, and
/// model.safetensors is the default weights when --gguf is absent.
const FILES: [&str; 4] = [
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
];

#[derive(Parser)]
#[command(about = "Download the openai/privacy-filter checkpoint", long_about = None)]
struct Args {
    /// Directory to populate; created if it does not exist
    #[arg(short, long, value_name = "DIR")]
    dest: PathBuf,

    #[arg(long, default_value = REPO)]
    repo: String,

    /// Branch, tag, or commit to pull. Defaults to the repo's main.
    #[arg(long)]
    revision: Option<String>,

    /// Fetch an extra file from the repo, e.g. a quantized .gguf. Repeatable.
    #[arg(long = "file", value_name = "NAME")]
    extra: Vec<String>,
}

/// hf-hub hands back a path inside its own cache, so copy it out into the layout the examples
/// expect. Same-size means same file here: the hub cache is keyed by content hash.
fn place(cached: &Path, dest: &Path, name: &str) -> Result<bool> {
    let target = dest.join(name);
    let want = fs::metadata(cached)?.len();
    if let Ok(have) = fs::metadata(&target) {
        if have.len() == want {
            return Ok(false);
        }
    }
    fs::copy(cached, &target).with_context(|| format!("copying {name} into {}", dest.display()))?;
    Ok(true)
}

fn main() -> Result<()> {
    let args = Args::parse();

    fs::create_dir_all(&args.dest).with_context(|| format!("creating {}", args.dest.display()))?;

    let api = ApiBuilder::from_env().with_progress(true).build()?;
    let repo = match &args.revision {
        Some(rev) => Repo::with_revision(args.repo.clone(), RepoType::Model, rev.clone()),
        None => Repo::model(args.repo.clone()),
    };
    let api = api.repo(repo);

    for name in FILES.iter().map(|s| s.to_string()).chain(args.extra) {
        let cached = api
            .get(&name)
            .with_context(|| format!("fetching {name} from {}", args.repo))?;
        let copied = place(&cached, &args.dest, &name)?;
        eprintln!("{name}: {}", if copied { "written" } else { "up to date" });
    }

    eprintln!("\n{} is ready:", args.dest.display());
    eprintln!(
        "  cargo run --release -p mistralrs-core --example privacy_filter_server -- --model {}",
        args.dest.display()
    );

    Ok(())
}
