//! A small web UI over openai/privacy-filter: paste text, get the PII highlighted and redacted.
//!
//!   cargo run --release -p mistralrs-core --example privacy_filter_server -- \
//!       --model <hf-snapshot-dir> [--gguf <file.gguf>] [--port 8080]
//!
//! The model runs on the CPU and each forward pass already saturates the rayon pool, so
//! connections are served one at a time. Set RAYON_NUM_THREADS to cap the thread count.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::time::Instant;
use std::{fs, thread};

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;

use mistralrs_core::privacy_filter::{
    decode, log_softmax, redact, span_range, Config, GgufPrivacyFilter, PrivacyFilter, Span, TagSet,
};

/// Longest document we will accept, in tokens. The attention band makes memory linear, but a
/// chunk still has to fit one forward pass.
const MAX_TOKENS: usize = 65536;

/// Detected spans plus the tokenizer's byte offsets, which map them back onto the input.
type Analysis = (Vec<Span>, Vec<(usize, usize)>);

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

struct App {
    model: Backend,
    tokenizer: Tokenizer,
    tagset: TagSet,
    n_lab: usize,
    halo: usize,
    core: usize,
}

impl App {
    /// Chunked so a long document costs bounded memory: a token's receptive field is `n_layer`
    /// stacked windows, so a core carrying that much halo on each side sees the same context a
    /// full-document pass would. One global Viterbi then spans the core boundaries.
    fn analyze(&self, text: &str) -> Result<Analysis> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(anyhow::Error::msg)?;
        let ids: Vec<u32> = encoding.get_ids().to_vec();
        let offsets: Vec<(usize, usize)> = encoding.get_offsets().to_vec();
        let n_tok = ids.len();

        if n_tok == 0 {
            return Ok((Vec::new(), offsets));
        }
        if n_tok > MAX_TOKENS {
            bail!("input is {n_tok} tokens, the limit is {MAX_TOKENS}");
        }

        let (halo, core) = if n_tok <= self.core + 2 * self.halo {
            (0, n_tok)
        } else {
            (self.halo, self.core)
        };

        let mut logp = vec![0f32; n_tok * self.n_lab];
        let mut beg = 0;
        while beg < n_tok {
            let end = (beg + core).min(n_tok);
            let lo = beg.saturating_sub(halo);
            let hi = (end + halo).min(n_tok);

            let chunk = Tensor::new(&ids[lo..hi], self.model.device())?.unsqueeze(0)?;
            let out = self
                .model
                .forward(&chunk)?
                .to_dtype(DType::F32)?
                .to_vec2::<f32>()?;

            for i in beg..end {
                let row = &mut logp[i * self.n_lab..(i + 1) * self.n_lab];
                row.copy_from_slice(&out[i - lo]);
                log_softmax(row);
            }
            beg = end;
        }

        Ok((decode(&logp, n_tok, &self.tagset), offsets))
    }
}

/// Byte-level BPE offsets can in principle land inside a multi-byte char; slicing there would
/// panic, so widen the range outward to the nearest char boundaries.
fn snap(text: &str, (mut b, mut e): (usize, usize)) -> (usize, usize) {
    while b > 0 && !text.is_char_boundary(b) {
        b -= 1;
    }
    while e < text.len() && !text.is_char_boundary(e) {
        e += 1;
    }
    (b, e.max(b))
}

fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(c),
        }
    }
    out
}

/// application/x-www-form-urlencoded, enough for one textarea.
fn form_decode(body: &str, key: &str) -> Option<String> {
    for pair in body.split('&') {
        let (k, v) = pair.split_once('=')?;
        if k != key {
            continue;
        }
        let bytes = v.as_bytes();
        let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
        let mut i = 0;
        while i < bytes.len() {
            match bytes[i] {
                b'+' => {
                    out.push(b' ');
                    i += 1;
                }
                b'%' if i + 2 < bytes.len() => {
                    let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).ok()?;
                    out.push(u8::from_str_radix(hex, 16).ok()?);
                    i += 3;
                }
                b => {
                    out.push(b);
                    i += 1;
                }
            }
        }
        return String::from_utf8(out).ok();
    }
    None
}

const STYLE: &str = "
body{font:16px/1.5 system-ui,sans-serif;max-width:56rem;margin:2rem auto;padding:0 1rem;
     color:#111;background:#fff}
@media(prefers-color-scheme:dark){body{color:#eee;background:#151515}
  textarea,table{background:#1e1e1e;color:#eee;border-color:#444}
  mark{color:#111}}
textarea{width:100%;height:11rem;font:14px/1.5 ui-monospace,monospace;padding:.6rem;
     border:1px solid #ccc;border-radius:6px}
button{margin-top:.6rem;padding:.5rem 1.1rem;font-size:1rem;border-radius:6px;
     border:1px solid #888;cursor:pointer}
pre{white-space:pre-wrap;word-wrap:break-word;background:#f6f6f6;padding:.8rem;border-radius:6px}
@media(prefers-color-scheme:dark){pre{background:#1e1e1e}}
table{border-collapse:collapse;width:100%;margin-top:.5rem}
th,td{text-align:left;padding:.35rem .6rem;border-bottom:1px solid #ddd;font-size:.95rem}
@media(prefers-color-scheme:dark){th,td{border-color:#333}}
mark{padding:.05rem .15rem;border-radius:3px}
.meta{color:#777;font-size:.85rem}
";

/// One colour per PII type, stable across requests because the tagset order is fixed.
fn colour(ty: usize) -> &'static str {
    const C: [&str; 8] = [
        "#ffd6d6", "#d6ecff", "#e2ffd6", "#fff3c4", "#ecd6ff", "#d6fff4", "#ffe0c4", "#f0d6d6",
    ];
    C[ty % C.len()]
}

fn page(body: &str) -> String {
    format!(
        "<!doctype html><html><head><meta charset=utf-8>\
         <title>privacy-filter</title><style>{STYLE}</style></head><body>{body}</body></html>"
    )
}

fn form(text: &str) -> String {
    format!(
        "<h1>privacy-filter</h1>\
         <p class=meta>openai/privacy-filter, running locally on the CPU.</p>\
         <form method=post action=/>\
         <textarea name=text placeholder=\"Paste text that may contain PII...\">{}</textarea>\
         <br><button type=submit>Detect PII</button></form>",
        html_escape(text)
    )
}

fn render(app: &App, text: &str, spans: &[Span], offsets: &[(usize, usize)], took: f64) -> String {
    let mut out = form(text);

    if spans.is_empty() {
        let _ = write!(out, "<h2>No PII detected</h2><p class=meta>{took:.2} s</p>");
        return page(&out);
    }

    let _ = write!(
        out,
        "<h2>{} span{} found</h2><p class=meta>{took:.2} s</p>",
        spans.len(),
        if spans.len() == 1 { "" } else { "s" }
    );

    // the original text with each span wrapped in a coloured mark
    let mut hl = String::new();
    let mut pos = 0;
    for sp in spans {
        let (b, e) = snap(text, span_range(sp, offsets, text));
        if b < pos {
            continue;
        }
        hl.push_str(&html_escape(&text[pos..b]));
        let _ = write!(
            hl,
            "<mark style=\"background:{}\" title=\"{} ({:.3})\">{}</mark>",
            colour(sp.ty),
            html_escape(&app.tagset.types[sp.ty]),
            sp.score,
            html_escape(&text[b..e])
        );
        pos = e;
    }
    hl.push_str(&html_escape(&text[pos..]));
    let _ = write!(out, "<h3>Highlighted</h3><pre>{hl}</pre>");

    let _ = write!(
        out,
        "<h3>Redacted</h3><pre>{}</pre>",
        html_escape(&redact(spans, offsets, text, &app.tagset))
    );

    out.push_str("<h3>Spans</h3><table><tr><th>type<th>score<th>text</tr>");
    for sp in spans {
        let (b, e) = snap(text, span_range(sp, offsets, text));
        let _ = write!(
            out,
            "<tr><td><mark style=\"background:{}\">{}</mark><td>{:.4}<td>{}</tr>",
            colour(sp.ty),
            html_escape(&app.tagset.types[sp.ty]),
            sp.score,
            html_escape(&text[b..e])
        );
    }
    out.push_str("</table>");

    page(&out)
}

fn respond(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: text/html; charset=utf-8\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn handle(app: &App, stream: &mut TcpStream) -> Result<()> {
    let mut reader = BufReader::new(stream.try_clone()?);

    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        return Ok(());
    }
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("");

    let mut len = 0usize;
    loop {
        let mut h = String::new();
        if reader.read_line(&mut h)? == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        if let Some(v) = h.to_ascii_lowercase().strip_prefix("content-length:") {
            len = v.trim().parse().unwrap_or(0);
        }
    }

    if method != "POST" {
        return Ok(respond(stream, "200 OK", &page(&form("")))?);
    }

    let mut body = vec![0u8; len];
    reader.read_exact(&mut body)?;
    let text = form_decode(std::str::from_utf8(&body)?, "text").unwrap_or_default();

    let t = Instant::now();
    match app.analyze(&text) {
        Ok((spans, offsets)) => {
            let html = render(app, &text, &spans, &offsets, t.elapsed().as_secs_f64());
            respond(stream, "200 OK", &html)?;
        }
        Err(e) => {
            let html = page(&format!(
                "{}<p><b>Error:</b> {}</p>",
                form(&text),
                html_escape(&e.to_string())
            ));
            respond(stream, "400 Bad Request", &html)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut model_dir = None;
    let mut gguf: Option<PathBuf> = None;
    let mut port = 8080u16;
    let mut budget = 3072usize;

    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" | "-m" => model_dir = it.next().map(PathBuf::from),
            "--gguf" => gguf = it.next().map(PathBuf::from),
            "--port" => port = it.next().context("--port needs a value")?.parse()?,
            "--budget" => budget = it.next().context("--budget needs a value")?.parse()?,
            other => bail!("unknown argument: {other}"),
        }
    }
    let model_dir = model_dir.context("--model <hf-snapshot-dir> is required")?;

    let cfg: Config = serde_json::from_str(&fs::read_to_string(model_dir.join("config.json"))?)?;
    let tokenizer =
        Tokenizer::from_file(model_dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;

    let halo = cfg.halo();
    if budget <= 2 * halo {
        bail!("--budget {budget} must exceed 2*{halo}");
    }
    let core = budget - 2 * halo;

    let device = Device::Cpu;
    let t = Instant::now();
    let model = match &gguf {
        Some(p) => Backend::Gguf(GgufPrivacyFilter::load(p, budget, &device)?),
        None => Backend::Safetensors(PrivacyFilter::from_safetensors(
            &cfg,
            &model_dir.join("model.safetensors"),
            &device,
            budget,
        )?),
    };

    let labels = model.labels(&cfg);
    let app = App {
        n_lab: labels.len(),
        tagset: TagSet::new(&labels),
        model,
        tokenizer,
        halo,
        core,
    };

    eprintln!(
        "loaded in {:.1}s, {} rayon threads, cores of {core} with a {halo} token halo",
        t.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );
    eprintln!("listening on http://127.0.0.1:{port}");

    let listener = TcpListener::bind(("127.0.0.1", port))?;
    for stream in listener.incoming() {
        // a forward pass already uses every core, so requests are served one at a time
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("accept: {e}");
                continue;
            }
        };
        if let Err(e) = handle(&app, &mut stream) {
            eprintln!("request: {e}");
        }
        let _ = stream.flush();
        drop(stream);
        thread::yield_now();
    }

    Ok(())
}
