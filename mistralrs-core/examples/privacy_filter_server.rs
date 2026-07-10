//! A local pseudonymization service over openai/privacy-filter. Paste text with PII and get back
//! three things: the text with each entity replaced by a stable placeholder (`[[PRIVATE_PERSON_1]]`,
//! reused for every mention of that entity), the placeholder->original mapping to keep, and an
//! instruction to paste alongside so a downstream LLM leaves the placeholders intact. The reverse
//! takes the model's reply plus your mapping and restores the originals.
//!
//!   cargo run --release -p mistralrs-core --example privacy_filter_server -- --help
//!   cargo run --release -p mistralrs-core --example privacy_filter_server -- \
//!       --model <hf-snapshot-dir> [--gguf <file.gguf>]
//!
//! The UI has two pages: `/` obfuscates, `/restore` puts the originals back. With --json it serves
//! the same two operations as an API. Start it with `--json --port 8080`, then:
//!
//!   $ curl -sd '{"text":"Hi, I am Jane Doe, call me at 555-0134."}' localhost:8080/pseudonymize
//!   {
//!     "took_secs": 0.0996,
//!     "obfuscated": "Hi, I am [[PRIVATE_PERSON_1]], call me at [[PRIVATE_PHONE_1]].",
//!     "mapping": {"[[PRIVATE_PERSON_1]]": "Jane Doe", "[[PRIVATE_PHONE_1]]": "555-0134"},
//!     "entities": [{"placeholder":"[[PRIVATE_PERSON_1]]","original":"Jane Doe","type":"private_person"}, ...],
//!     "instruction": "The text below has had private information replaced ..."
//!   }
//!   $ curl -sd '{"text":"Thanks [[PRIVATE_PERSON_1]]!","mapping":{"[[PRIVATE_PERSON_1]]":"Jane Doe"}}' \
//!       localhost:8080/restore
//!   {"restored": "Thanks Jane Doe!"}
//!
//! Failures keep the status code and carry `{"error": "..."}`. With --token, add
//! `-H 'Authorization: Bearer SECRET'`.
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
    decode, detect_belgian, log_softmax, mapping_json, pseudonymize, pseudonymize_ranges, restore,
    span_range, Config, GgufPrivacyFilter, PrivacyFilter, Pseudonymized, Span, TagSet,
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

    /// Disable the Belgian checksum pass (NISS/IBAN/BTW), which is on by default and overlays the
    /// model with correctly-typed, validated spans.
    #[arg(long)]
    no_be_ids: bool,
}

/// GET / in --json mode, since a browser pointed at the service should learn how to call it.
const USAGE_JSON: &str = concat!(
    r#"{"usage":"POST /pseudonymize with {\"text\": \"...\"} returns "#,
    r#"{\"took_secs\", \"obfuscated\", \"mapping\": {placeholder: original}, "#,
    r#"\"entities\": [{\"placeholder\", \"original\", \"type\"}], \"instruction\"}. "#,
    r#"POST /restore with {\"text\": \"...\", \"mapping\": {placeholder: original}} "#,
    r#"returns {\"restored\"}."}"#,
    "\n"
);

#[derive(serde::Deserialize)]
struct PseudonymizeRequest {
    text: String,
}

#[derive(serde::Deserialize)]
struct RestoreRequest {
    text: String,
    #[serde(default)]
    mapping: std::collections::HashMap<String, String>,
}

#[derive(serde::Serialize)]
struct EntityJson<'a> {
    placeholder: &'a str,
    original: &'a str,
    #[serde(rename = "type")]
    ty: &'a str,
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
    be_ids: bool,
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
nav{margin-bottom:1rem}nav a{margin-right:1.2rem;font-weight:600}
label{display:block;margin-top:1rem;font-weight:600}
textarea[readonly]{height:auto;min-height:5rem}
.copy{color:#777;font-size:.8rem;font-weight:400}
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

const NAV: &str = "<nav><a href=/>Obfuscate</a><a href=/restore>Restore</a></nav>\
     <p class=meta>openai/privacy-filter, running locally on the CPU. Nothing leaves this machine.</p>";

fn obfuscate_form(text: &str) -> String {
    format!(
        "<h1>privacy-filter</h1>{NAV}\
         <form method=post action=/>\
         <label for=text>Text with PII</label>\
         <textarea id=text name=text placeholder=\"Paste text that may contain PII...\">{}</textarea>\
         <br><button type=submit>Obfuscate</button></form>",
        html_escape(text)
    )
}

fn restore_form(text: &str, mapping: &str, err: Option<&str>) -> String {
    let mut out = format!(
        "<h1>privacy-filter</h1>{NAV}\
         <form method=post action=/restore>\
         <label for=rtext>The LLM reply, still holding placeholders</label>\
         <textarea id=rtext name=text placeholder=\"Paste the reply that still has [[...]] tokens...\">{}</textarea>\
         <label for=rmap>Your saved mapping (JSON)</label>\
         <textarea id=rmap name=mapping placeholder='{{\"[[PRIVATE_PERSON_1]]\": \"Andrew\"}}'>{}</textarea>\
         <br><button type=submit>Restore</button></form>",
        html_escape(text),
        html_escape(mapping)
    );
    if let Some(e) = err {
        let _ = write!(out, "<p><b>Error:</b> {}</p>", html_escape(e));
    }
    out
}

/// A readonly textarea the user can select and copy. Inline JS is blocked by the CSP, so there is
/// no copy button by design; the value is the whole point, so it must not be truncated.
fn output_box(label: &str, value: &str) -> String {
    format!(
        "<label>{} <span class=copy>(click, select all, copy)</span></label>\
         <textarea readonly rows=6>{}</textarea>",
        html_escape(label),
        html_escape(value)
    )
}

fn render_obfuscate(
    app: &App,
    text: &str,
    spans: &[Span],
    offsets: &[(usize, usize)],
    p: &Pseudonymized,
    took: f64,
) -> String {
    let mut out = obfuscate_form(text);

    if p.entities.is_empty() {
        let _ = write!(
            out,
            "<h2>No PII detected</h2><p class=meta>{took:.2} s. The text is unchanged.</p>"
        );
        return page(&out);
    }

    let _ = write!(
        out,
        "<h2>{} entit{} across {} mention{}</h2><p class=meta>{took:.2} s</p>",
        p.entities.len(),
        if p.entities.len() == 1 { "y" } else { "ies" },
        spans.len(),
        if spans.len() == 1 { "" } else { "s" }
    );

    out.push_str(&output_box(
        "1. Obfuscated text - send this to the LLM",
        &p.text,
    ));
    out.push_str(&output_box(
        "2. Instruction - paste this alongside the text",
        &p.instruction,
    ));
    out.push_str(&output_box(
        "3. Mapping - keep this private, you need it to restore the reply",
        &mapping_json(&p.entities),
    ));

    let mut ph: std::collections::HashMap<(&str, &str), &str> = std::collections::HashMap::new();
    for e in &p.entities {
        ph.insert((e.ty.as_str(), e.original.as_str()), e.placeholder.as_str());
    }

    let mut hl = String::new();
    let mut pos = 0;
    for sp in spans {
        let (rb, re) = span_range(sp, offsets, text);
        let (b, e) = snap(text, (rb, re));
        if b < pos {
            continue;
        }
        hl.push_str(&html_escape(&text[pos..b]));
        let ty = app.tagset.types[sp.ty].as_str();
        let placeholder = ph.get(&(ty, &text[rb..re])).copied().unwrap_or("?");
        let _ = write!(
            hl,
            "<mark style=\"background:{}\" title=\"{}\">{}</mark>",
            colour(sp.ty),
            html_escape(placeholder),
            html_escape(&text[b..e])
        );
        pos = e;
    }
    hl.push_str(&html_escape(&text[pos..]));
    let _ = write!(out, "<h3>What was replaced</h3><pre>{hl}</pre>");

    out.push_str("<h3>Entities</h3><table><tr><th>placeholder<th>type<th>original</tr>");
    for e in &p.entities {
        let _ = write!(
            out,
            "<tr><td>{}<td>{}<td>{}</tr>",
            html_escape(&e.placeholder),
            html_escape(&e.ty),
            html_escape(&e.original)
        );
    }
    out.push_str("</table>");

    page(&out)
}

fn render_restore(text: &str, mapping: &str, restored: &str) -> String {
    let mut out = restore_form(text, mapping, None);
    out.push_str(&output_box("Restored text", restored));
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

#[derive(serde::Serialize)]
struct PseudonymizeResponse<'a> {
    took_secs: f64,
    obfuscated: &'a str,
    mapping: serde_json::Value,
    entities: Vec<EntityJson<'a>>,
    instruction: &'a str,
}

#[derive(serde::Serialize)]
struct RestoreResponse {
    restored: String,
}

fn pseudonymize_json(p: &Pseudonymized, took: f64) -> String {
    let mapping: serde_json::Value =
        serde_json::from_str(&mapping_json(&p.entities)).unwrap_or(serde_json::Value::Null);
    let entities = p
        .entities
        .iter()
        .map(|e| EntityJson {
            placeholder: &e.placeholder,
            original: &e.original,
            ty: &e.ty,
        })
        .collect();
    let body = PseudonymizeResponse {
        took_secs: took,
        obfuscated: &p.text,
        mapping,
        entities,
        instruction: &p.instruction,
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
    let known = path == "/" || path == "/restore" || (app.json && path == "/pseudonymize");
    if !known {
        return Ok(fail(app, stream, "404 Not Found", path)?);
    }

    match method.as_str() {
        "GET" => {
            if app.json {
                return Ok(respond_json(stream, "200 OK", USAGE_JSON)?);
            }
            let body = if path == "/restore" {
                page(&restore_form("", "", None))
            } else {
                page(&obfuscate_form(""))
            };
            return Ok(respond(stream, "200 OK", &body)?);
        }
        // a HEAD response carries the headers of the GET but no body
        "HEAD" => {
            let (ctype, body) = if app.json {
                ("application/json", USAGE_JSON.to_string())
            } else if path == "/restore" {
                (
                    "text/html; charset=utf-8",
                    page(&restore_form("", "", None)),
                )
            } else {
                ("text/html; charset=utf-8", page(&obfuscate_form("")))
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

    if path == "/restore" {
        handle_restore(app, stream, peer, &body)
    } else {
        handle_obfuscate(app, stream, peer, &body)
    }
}

/// Detect PII, then replace each entity with its placeholder. Serves the three-part obfuscation
/// result: the obfuscated text, the mapping to keep, and the instruction for the LLM.
/// Model detections, optionally overlaid with the Belgian checksum pass. A Belgian span wins over
/// any model span it overlaps, so a NISS reads as be_national_number instead of a mistyped phone,
/// and validated formats the model misses (French-context VAT) still get redacted.
fn obfuscate(app: &App, text: &str, spans: &[Span], offsets: &[(usize, usize)]) -> Pseudonymized {
    if !app.be_ids {
        return pseudonymize(spans, offsets, text, &app.tagset);
    }

    let mut ranges: Vec<(usize, usize, String)> = Vec::new();
    let mut pos = 0;
    for sp in spans {
        let (beg, end) = span_range(sp, offsets, text);
        if beg < pos {
            continue;
        }
        ranges.push((beg, end, app.tagset.types[sp.ty].clone()));
        pos = end;
    }

    let be = detect_belgian(text);
    ranges.retain(|(b, e, _)| !be.iter().any(|s| s.begin < *e && s.end > *b));
    ranges.extend(be.into_iter().map(|s| (s.begin, s.end, s.kind.to_string())));
    ranges.sort_by_key(|&(b, _, _)| b);

    let refs: Vec<(usize, usize, &str)> = ranges
        .iter()
        .map(|(b, e, t)| (*b, *e, t.as_str()))
        .collect();
    pseudonymize_ranges(&refs, text)
}

fn handle_obfuscate(
    app: &App,
    stream: &mut TcpStream,
    peer: SocketAddr,
    body: &[u8],
) -> Result<()> {
    let text = if app.json {
        match serde_json::from_slice::<PseudonymizeRequest>(body) {
            Ok(r) => r.text,
            Err(e) => return Ok(fail(app, stream, "400 Bad Request", &e.to_string())?),
        }
    } else {
        std::str::from_utf8(body)
            .ok()
            .and_then(|b| form_decode(b, "text"))
            .unwrap_or_default()
    };

    let t = Instant::now();
    match app.analyze(&text) {
        Ok((spans, offsets)) => {
            let secs = t.elapsed().as_secs_f64();
            let p = obfuscate(app, &text, &spans, &offsets);
            // never log the submitted text: it is exactly what the user asked us to keep private
            eprintln!(
                "{peer}: obfuscate {} bytes, {} entities, {secs:.2}s",
                text.len(),
                p.entities.len()
            );
            if app.json {
                respond_json(stream, "200 OK", &pseudonymize_json(&p, secs))?;
            } else {
                let html = render_obfuscate(app, &text, &spans, &offsets, &p, secs);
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
                    obfuscate_form(&text),
                    html_escape(&e.to_string())
                ));
                respond(stream, "400 Bad Request", &html)?;
            }
        }
    }
    Ok(())
}

/// Put the originals back. No model runs here: it is a pure text substitution driven by the
/// mapping the user saved when they obfuscated.
fn handle_restore(app: &App, stream: &mut TcpStream, peer: SocketAddr, body: &[u8]) -> Result<()> {
    if app.json {
        let req: RestoreRequest = match serde_json::from_slice(body) {
            Ok(r) => r,
            Err(e) => return Ok(fail(app, stream, "400 Bad Request", &e.to_string())?),
        };
        eprintln!(
            "{peer}: restore {} bytes, {} keys",
            req.text.len(),
            req.mapping.len()
        );
        let restored = restore(&req.text, &req.mapping);
        let body = serde_json::to_string(&RestoreResponse { restored })
            .unwrap_or_else(|e| err_json(&e.to_string()));
        return Ok(respond_json(stream, "200 OK", &body)?);
    }

    let form = std::str::from_utf8(body).ok();
    let text = form
        .and_then(|b| form_decode(b, "text"))
        .unwrap_or_default();
    let mapping_raw = form
        .and_then(|b| form_decode(b, "mapping"))
        .unwrap_or_default();

    let mapping: std::collections::HashMap<String, String> = if mapping_raw.trim().is_empty() {
        std::collections::HashMap::new()
    } else {
        match serde_json::from_str(&mapping_raw) {
            Ok(m) => m,
            Err(e) => {
                let msg = format!("mapping is not valid JSON: {e}");
                let html = page(&restore_form(&text, &mapping_raw, Some(&msg)));
                return Ok(respond(stream, "400 Bad Request", &html)?);
            }
        }
    };

    eprintln!(
        "{peer}: restore {} bytes, {} keys",
        text.len(),
        mapping.len()
    );
    let restored = restore(&text, &mapping);
    Ok(respond(
        stream,
        "200 OK",
        &render_restore(&text, &mapping_raw, &restored),
    )?)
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
        be_ids: !args.no_be_ids,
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
