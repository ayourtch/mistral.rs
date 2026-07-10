//! A small web UI over openai/privacy-filter: paste text, get the PII highlighted and redacted.
//!
//!   cargo run --release -p mistralrs-core --example privacy_filter_server -- \
//!       --model <hf-snapshot-dir> [--gguf <file.gguf>] [--host 0.0.0.0] [--port 8080] \
//!       [--token SECRET] [--max-body 1048576] [--timeout 30] [--max-conns 64]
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

use anyhow::{bail, Context, Result};
use candle_core::{DType, Device, Tensor};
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

fn err_page(status: &str, msg: &str) -> String {
    page(&format!(
        "<h1>{}</h1><p>{}</p>",
        html_escape(status),
        html_escape(msg)
    ))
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
            return Ok(respond(
                stream,
                "400 Bad Request",
                &err_page("400 Bad Request", &e.to_string()),
            )?);
        }
    };

    if !authorized {
        return Ok(respond(
            stream,
            "401 Unauthorized",
            &err_page("401 Unauthorized", "missing or wrong bearer token"),
        )?);
    }

    let path = path.split('?').next().unwrap_or("/");
    if path == "/healthz" {
        return Ok(respond_text(stream, "200 OK", "ok\n")?);
    }
    if path != "/" {
        return Ok(respond(
            stream,
            "404 Not Found",
            &err_page("404 Not Found", path),
        )?);
    }

    match method.as_str() {
        "GET" => return Ok(respond(stream, "200 OK", &page(&form("")))?),
        // a HEAD response carries the headers of the GET but no body
        "HEAD" => {
            let body = page(&form(""));
            return Ok(write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n\
                 Content-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            )?);
        }
        "POST" => {}
        _ => {
            return Ok(respond(
                stream,
                "405 Method Not Allowed",
                &err_page("405 Method Not Allowed", &method),
            )?)
        }
    }

    if len > app.limits.max_body {
        // say so before reading, so we never allocate the body
        return Ok(respond(
            stream,
            "413 Payload Too Large",
            &err_page(
                "413 Payload Too Large",
                &format!("body is {len} bytes, limit is {}", app.limits.max_body),
            ),
        )?);
    }

    if expect_continue {
        stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
    }

    let mut body = vec![0u8; len];
    if reader.read_exact(&mut body).is_err() {
        return Ok(respond(
            stream,
            "400 Bad Request",
            &err_page("400 Bad Request", "short body"),
        )?);
    }
    let text = std::str::from_utf8(&body)
        .ok()
        .and_then(|b| form_decode(b, "text"))
        .unwrap_or_default();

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
            let html = render(app, &text, &spans, &offsets, secs);
            respond(stream, "200 OK", &html)?;
        }
        Err(e) => {
            eprintln!("{peer}: rejected: {e}");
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
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut budget = 3072usize;
    let mut max_body = 1024 * 1024usize;
    let mut timeout = 30u64;
    let mut max_conns = 64usize;
    let mut token: Option<String> = std::env::var("PF_TOKEN").ok();

    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--model" | "-m" => model_dir = it.next().map(PathBuf::from),
            "--gguf" => gguf = it.next().map(PathBuf::from),
            "--host" => host = it.next().context("--host needs a value")?,
            "--port" => port = it.next().context("--port needs a value")?.parse()?,
            "--budget" => budget = it.next().context("--budget needs a value")?.parse()?,
            "--max-body" => max_body = it.next().context("--max-body needs a value")?.parse()?,
            "--timeout" => timeout = it.next().context("--timeout needs a value")?.parse()?,
            "--max-conns" => max_conns = it.next().context("--max-conns needs a value")?.parse()?,
            "--token" => token = it.next(),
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
    let app = Arc::new(App {
        n_lab: labels.len(),
        tagset: TagSet::new(&labels),
        model: Mutex::new(model),
        tokenizer,
        halo,
        core,
        limits: Limits {
            max_body,
            timeout: Duration::from_secs(timeout),
            max_conns,
            token,
        },
    });

    eprintln!(
        "loaded in {:.1}s, {} rayon threads, cores of {core} with a {halo} token halo",
        t.elapsed().as_secs_f64(),
        rayon::current_num_threads()
    );

    let listener = TcpListener::bind((host.as_str(), port))?;
    eprintln!("listening on http://{host}:{port}");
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
