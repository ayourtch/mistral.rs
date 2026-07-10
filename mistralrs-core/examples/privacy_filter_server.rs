//! A small web UI over openai/privacy-filter: paste text, get the PII highlighted and redacted.
//!
//!   cargo run --release -p mistralrs-core --example privacy_filter_server -- --help
//!   cargo run --release -p mistralrs-core --example privacy_filter_server -- \
//!       --model <hf-snapshot-dir> [--gguf <file.gguf>]
//!
//! With --json it serves the same analysis as an API instead of the UI. Start it with
//! `--json --port 8080`, then POST the text you want analysed:
//!
//!   $ curl -sd '{"text":"Hi, I am Jane Doe, call me at 555-0134."}' localhost:8080
//!   {
//!     "took_secs": 0.0996,
//!     "redacted": "Hi, I am [private_person], call me at [private_phone].",
//!     "spans": [
//!       {"type":"private_person","score":0.99999,"begin":9,"end":17,"text":"Jane Doe"},
//!       {"type":"private_phone","score":0.99999,"begin":30,"end":38,"text":"555-0134"}
//!     ]
//!   }
//!
//! `begin`/`end` are byte offsets into the text you sent. Failures keep the status code and
//! carry `{"error": "..."}`. With --token, add `-H 'Authorization: Bearer SECRET'`.
//!
//! Defaults to 127.0.0.1. Pass --host to expose it, and --token to require
//! `Authorization: Bearer SECRET`. There is still no TLS: put it behind a reverse proxy.
//!
//! A forward pass already saturates the rayon pool, so inference is serialized behind a mutex;
//! connections are handled on their own threads so a slow client cannot stall the model.

use std::fmt::Write as _;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use std::{fs, thread};

use anyhow::{bail, Result};
use candle_core::{DType, Device, Tensor};
use clap::Parser;
use tokenizers::Tokenizer;

use mistralrs_core::privacy_filter::{
    decode, log_softmax, redact, span_range, Config, GgufPrivacyFilter, PrivacyFilter, Span, TagSet,
};

/// Longest document we will accept, in tokens. The attention band makes memory linear, but a
/// chunk still has to fit one forward pass.
const MAX_TOKENS: usize = 65536;

/// A request line plus headers never legitimately needs more than this.
const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_HEADER_LINES: usize = 64;

/// Read when --token is absent, so the secret need not appear in the process table.
const TOKEN_ENV: &str = "PF_TOKEN";

#[derive(Parser)]
#[command(about = "A web UI over openai/privacy-filter", long_about = None)]
struct Args {
    /// Directory holding config.json, tokenizer.json, and model.safetensors
    #[arg(short = 'm', long = "model", value_name = "HF_SNAPSHOT_DIR")]
    model_dir: PathBuf,

    /// Load weights from this GGUF file instead of model.safetensors
    #[arg(long)]
    gguf: Option<PathBuf>,

    /// Address to bind. Anything other than loopback wants --token and a TLS proxy in front.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Attention window, in tokens. Must exceed twice the model's halo.
    #[arg(long, default_value_t = 3072)]
    budget: usize,

    /// Largest request body accepted, in bytes
    #[arg(long, default_value_t = 1024 * 1024)]
    max_body: usize,

    /// Per-connection read and write timeout, in seconds
    #[arg(long, default_value_t = 30)]
    timeout: u64,

    /// Connections served concurrently before we start replying 503
    #[arg(long, default_value_t = 64)]
    max_conns: usize,

    /// Require `Authorization: Bearer <token>`. Defaults to $PF_TOKEN, else no auth.
    #[arg(long)]
    token: Option<String>,

    /// Serve JSON instead of the HTML UI: POST {"text": "..."} and get back the spans and the
    /// redacted text.
    #[arg(long)]
    json: bool,
}

/// GET / in --json mode, since a browser pointed at the service should learn how to call it.
const USAGE_JSON: &str = concat!(
    r#"{"usage":"POST / with {\"text\": \"...\"}, "#,
    r#"returns {\"took_secs\", \"redacted\", \"spans\": [{\"type\", \"score\", "#,
    r#"\"begin\", \"end\", \"text\"}]}. Offsets are byte indices into the request text."}"#,
    "\n"
);

#[derive(serde::Deserialize)]
struct AnalyzeRequest {
    text: String,
}

#[derive(serde::Serialize)]
struct SpanJson<'a> {
    #[serde(rename = "type")]
    ty: &'a str,
    score: f32,
    /// byte offsets into the request text
    begin: usize,
    end: usize,
    text: &'a str,
}

#[derive(serde::Serialize)]
struct AnalyzeResponse<'a> {
    took_secs: f64,
    redacted: String,
    spans: Vec<SpanJson<'a>>,
}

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

struct Limits {
    max_body: usize,
    timeout: Duration,
    max_conns: usize,
    token: Option<String>,
}

struct App {
    /// serialized: one forward pass already uses every core
    model: Mutex<Backend>,
    tokenizer: Tokenizer,
    tagset: TagSet,
    n_lab: usize,
    halo: usize,
    core: usize,
    limits: Limits,
    json: bool,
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

            let model = self
                .model
                .lock()
                .map_err(|_| anyhow::anyhow!("model poisoned"))?;
            let chunk = Tensor::new(&ids[lo..hi], model.device())?.unsqueeze(0)?;
            let out = model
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
         Content-Length: {}\r\nConnection: close\r\n\
         X-Content-Type-Options: nosniff\r\nReferrer-Policy: no-referrer\r\n\
         Content-Security-Policy: default-src 'none'; style-src 'unsafe-inline'\r\n\r\n{body}",
        body.len()
    )
}

fn respond_text(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: text/plain; charset=utf-8\r\n\
         Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    )
}

fn respond_json(stream: &mut TcpStream, status: &str, body: &str) -> std::io::Result<()> {
    write!(
        stream,
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\n\
         Content-Length: {}\r\nConnection: close\r\nX-Content-Type-Options: nosniff\r\n\r\n{body}",
        body.len()
    )
}

fn err_page(status: &str, msg: &str) -> String {
    page(&format!(
        "<h1>{}</h1><p>{}</p>",
        html_escape(status),
        html_escape(msg)
    ))
}

fn err_json(msg: &str) -> String {
    serde_json::json!({ "error": msg }).to_string()
}

/// Both modes share the status codes; only the body shape differs.
fn fail(app: &App, stream: &mut TcpStream, status: &str, msg: &str) -> std::io::Result<()> {
    if app.json {
        respond_json(stream, status, &err_json(msg))
    } else {
        respond(stream, status, &err_page(status, msg))
    }
}

fn render_json(
    app: &App,
    text: &str,
    spans: &[Span],
    offsets: &[(usize, usize)],
    took: f64,
) -> String {
    let redacted = redact(spans, offsets, text, &app.tagset);
    let spans = spans
        .iter()
        .map(|sp| {
            let (b, e) = snap(text, span_range(sp, offsets, text));
            SpanJson {
                ty: &app.tagset.types[sp.ty],
                score: sp.score,
                begin: b,
                end: e,
                text: &text[b..e],
            }
        })
        .collect();

    let body = AnalyzeResponse {
        took_secs: took,
        redacted,
        spans,
    };
    serde_json::to_string(&body).unwrap_or_else(|e| err_json(&e.to_string()))
}

/// Compares without an early exit, so the response time does not leak the token prefix.
fn ct_eq(a: &str, b: &str) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.bytes()
        .zip(b.bytes())
        .fold(0u8, |acc, (x, y)| acc | (x ^ y))
        == 0
}

/// Reads the request line and headers under a byte and line budget, so a peer cannot make us
/// buffer forever. Returns (method, path, content_length, authorized, expects_continue).
fn read_head(
    reader: &mut BufReader<TcpStream>,
    app: &App,
) -> Result<(String, String, usize, bool, bool)> {
    let mut line = String::new();
    if reader.read_line(&mut line)? == 0 {
        bail!("empty request");
    }
    if line.len() > MAX_HEADER_BYTES {
        bail!("request line too long");
    }

    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut len = 0usize;
    let mut seen = 0usize;
    let mut budget = MAX_HEADER_BYTES;
    let mut authorized = app.limits.token.is_none();
    let mut expect_continue = false;

    loop {
        seen += 1;
        if seen > MAX_HEADER_LINES {
            bail!("too many headers");
        }
        let mut h = String::new();
        let n = reader.read_line(&mut h)?;
        if n == 0 || h == "\r\n" || h == "\n" {
            break;
        }
        budget = budget.saturating_sub(n);
        if budget == 0 {
            bail!("headers too large");
        }

        let lower = h.to_ascii_lowercase();
        if let Some(v) = lower.strip_prefix("content-length:") {
            len = v.trim().parse().unwrap_or(0);
        } else if lower.starts_with("transfer-encoding:") {
            bail!("chunked bodies are not supported");
        } else if lower.starts_with("expect:") && lower.contains("100-continue") {
            expect_continue = true;
        } else if let (Some(want), Some(v)) =
            (&app.limits.token, h.get(..).and_then(|x| x.split_once(':')))
        {
            if v.0.eq_ignore_ascii_case("authorization") {
                authorized =
                    v.1.trim()
                        .strip_prefix("Bearer ")
                        .map(str::trim)
                        .is_some_and(|got| ct_eq(got, want));
            }
        }
    }

    Ok((method, path, len, authorized, expect_continue))
}

fn handle(app: &App, stream: &mut TcpStream, peer: SocketAddr) -> Result<()> {
    stream.set_read_timeout(Some(app.limits.timeout))?;
    stream.set_write_timeout(Some(app.limits.timeout))?;
    stream.set_nodelay(true).ok();

    let mut reader = BufReader::new(stream.try_clone()?);
    let (method, path, len, authorized, expect_continue) = match read_head(&mut reader, app) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("{peer}: bad request: {e}");
            return Ok(fail(app, stream, "400 Bad Request", &e.to_string())?);
        }
    };

    if !authorized {
        return Ok(fail(
            app,
            stream,
            "401 Unauthorized",
            "missing or wrong bearer token",
        )?);
    }

    let path = path.split('?').next().unwrap_or("/");
    if path == "/healthz" {
        return Ok(respond_text(stream, "200 OK", "ok\n")?);
    }
    if path != "/" {
        return Ok(fail(app, stream, "404 Not Found", path)?);
    }

    match method.as_str() {
        "GET" => {
            if app.json {
                respond_json(stream, "200 OK", USAGE_JSON)?;
            } else {
                respond(stream, "200 OK", &page(&form("")))?;
            }
            return Ok(());
        }
        // a HEAD response carries the headers of the GET but no body
        "HEAD" => {
            let (ctype, body) = if app.json {
                ("application/json", USAGE_JSON.to_string())
            } else {
                ("text/html; charset=utf-8", page(&form("")))
            };
            return Ok(write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: {ctype}\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )?);
        }
        "POST" => {}
        _ => return Ok(fail(app, stream, "405 Method Not Allowed", &method)?),
    }

    if len > app.limits.max_body {
        // say so before reading, so we never allocate the body
        return Ok(fail(
            app,
            stream,
            "413 Payload Too Large",
            &format!("body is {len} bytes, limit is {}", app.limits.max_body),
        )?);
    }

    if expect_continue {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }

    let mut body = vec![0u8; len];
    if reader.read_exact(&mut body).is_err() {
        return Ok(fail(app, stream, "400 Bad Request", "short body")?);
    }

    let text = if app.json {
        match serde_json::from_slice::<AnalyzeRequest>(&body) {
            Ok(r) => r.text,
            Err(e) => return Ok(fail(app, stream, "400 Bad Request", &e.to_string())?),
        }
    } else {
        std::str::from_utf8(&body)
            .ok()
            .and_then(|b| form_decode(b, "text"))
            .unwrap_or_default()
    };

    let t = Instant::now();
    match app.analyze(&text) {
        Ok((spans, offsets)) => {
            let secs = t.elapsed().as_secs_f64();
            // never log the submitted text: it is exactly what the user asked us to keep private
            eprintln!(
                "{peer}: {} bytes, {} spans, {secs:.2}s",
                text.len(),
                spans.len()
            );
            if app.json {
                let body = render_json(app, &text, &spans, &offsets, secs);
                respond_json(stream, "200 OK", &body)?;
            } else {
                let html = render(app, &text, &spans, &offsets, secs);
                respond(stream, "200 OK", &html)?;
            }
        }
        Err(e) => {
            eprintln!("{peer}: rejected: {e}");
            if app.json {
                respond_json(stream, "400 Bad Request", &err_json(&e.to_string()))?;
            } else {
                let html = page(&format!(
                    "{}<p><b>Error:</b> {}</p>",
                    form(&text),
                    html_escape(&e.to_string())
                ));
                respond(stream, "400 Bad Request", &html)?;
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let args = Args::parse();
    let budget = args.budget;
    let token = args.token.or_else(|| std::env::var(TOKEN_ENV).ok());

    let cfg: Config =
        serde_json::from_str(&fs::read_to_string(args.model_dir.join("config.json"))?)?;
    let tokenizer =
        Tokenizer::from_file(args.model_dir.join("tokenizer.json")).map_err(anyhow::Error::msg)?;

    let halo = cfg.halo();
    if budget <= 2 * halo {
        bail!("--budget {budget} must exceed 2*{halo}");
    }
    let core = budget - 2 * halo;

    let device = Device::Cpu;
    let t = Instant::now();
    let model = match &args.gguf {
        Some(p) => Backend::Gguf(GgufPrivacyFilter::load(p, budget, &device)?),
        None => Backend::Safetensors(PrivacyFilter::from_safetensors(
            &cfg,
            &args.model_dir.join("model.safetensors"),
            &device,
            budget,
        )?),
    };

    let labels = model.labels(&cfg);
    let app = Arc::new(App {
        n_lab: labels.len(),
        tagset: TagSet::new(&labels),
        model: Mutex::new(model),
        tokenizer,
        halo,
        core,
        json: args.json,
        limits: Limits {
            max_body: args.max_body,
            timeout: Duration::from_secs(args.timeout),
            max_conns: args.max_conns,
            token,
        },
    });

    eprintln!(
        "loaded in {:.1}s, {} rayon threads, cores of {core} with a {halo} token halo",
        t.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );

    let (host, port) = (args.host, args.port);
    let listener = TcpListener::bind((host.as_str(), port))?;
    let mode = if args.json { "json api" } else { "web ui" };
    eprintln!("listening on http://{host}:{port} ({mode})");
    if host != "127.0.0.1" && host != "localhost" && app.limits.token.is_none() {
        eprintln!("warning: bound to {host} without --token, and there is no TLS here");
    }

    let inflight = Arc::new(AtomicUsize::new(0));

    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(e) => {
                eprintln!("accept: {e}");
                continue;
            }
        };
        let peer = stream
            .peer_addr()
            .unwrap_or_else(|_| SocketAddr::from(([0, 0, 0, 0], 0)));

        if inflight.load(Ordering::Relaxed) >= app.limits.max_conns {
            let _ = respond(
                &mut stream,
                "503 Service Unavailable",
                &err_page("503 Service Unavailable", "too many connections"),
            );
            continue;
        }

        let app = Arc::clone(&app);
        let inflight = Arc::clone(&inflight);
        inflight.fetch_add(1, Ordering::Relaxed);

        // a panic in one request must not take the server down
        thread::spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                if let Err(e) = handle(&app, &mut stream, peer) {
                    eprintln!("{peer}: {e}");
                }
                let _ = stream.flush();
            }));
            if r.is_err() {
                eprintln!("{peer}: handler panicked");
            }
            inflight.fetch_sub(1, Ordering::Relaxed);
        });
    }

    Ok(())
}
