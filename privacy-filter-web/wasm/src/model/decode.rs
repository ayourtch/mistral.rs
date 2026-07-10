#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! The model emits BIOES tags over PII types. The tag sequence is decoded with a Viterbi pass
//! that only allows transitions producing well-formed spans.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Tag {
    O,
    B,
    I,
    E,
    S,
}

#[derive(Clone, Copy, Debug)]
pub struct Label {
    pub kind: Tag,
    /// index into `TagSet::types`, `usize::MAX` for O
    pub ty: usize,
}

#[derive(Debug)]
pub struct Span {
    pub tok_beg: usize,
    /// inclusive
    pub tok_end: usize,
    pub ty: usize,
    pub score: f32,
}

pub struct TagSet {
    pub labels: Vec<Label>,
    pub types: Vec<String>,
}

impl TagSet {
    pub fn new(labels: &[String]) -> Self {
        let mut types: Vec<String> = Vec::new();
        let mut out = Vec::with_capacity(labels.len());

        for name in labels {
            let bytes = name.as_bytes();
            if bytes.len() < 2 || bytes[1] != b'-' {
                out.push(Label {
                    kind: Tag::O,
                    ty: usize::MAX,
                });
                continue;
            }

            let kind = match bytes[0] {
                b'B' => Tag::B,
                b'I' => Tag::I,
                b'E' => Tag::E,
                b'S' => Tag::S,
                _ => Tag::O,
            };

            let ty_name = &name[2..];
            let ty = types.iter().position(|t| t == ty_name).unwrap_or_else(|| {
                types.push(ty_name.to_string());
                types.len() - 1
            });

            out.push(Label { kind, ty });
        }

        Self { labels: out, types }
    }

    fn can_follow(&self, prev: Label, cur: Label) -> bool {
        let prev_closed = matches!(prev.kind, Tag::O | Tag::E | Tag::S);
        if prev_closed {
            matches!(cur.kind, Tag::O | Tag::B | Tag::S)
        } else {
            // inside a span: only continue or close the same type
            matches!(cur.kind, Tag::I | Tag::E) && cur.ty == prev.ty
        }
    }
}

/// Turns one row of raw classifier logits into log-probabilities, in place.
pub fn log_softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::MIN, f32::max);
    let sum: f32 = row.iter().map(|v| (v - max).exp()).sum();
    let log_z = max + sum.ln();
    for v in row.iter_mut() {
        *v -= log_z;
    }
}

/// One global pass over the whole document, so a span may cross a chunk boundary.
pub fn decode(logp: &[f32], n_tok: usize, ts: &TagSet) -> Vec<Span> {
    let n_lab = ts.labels.len();
    const NEG_INF: f32 = -1e30;

    let mut dp = vec![NEG_INF; n_tok * n_lab];
    let mut bp = vec![0usize; n_tok * n_lab];

    for l in 0..n_lab {
        if !matches!(ts.labels[l].kind, Tag::I | Tag::E) {
            dp[l] = logp[l];
        }
    }

    for t in 1..n_tok {
        for cur in 0..n_lab {
            let mut best = NEG_INF;
            let mut arg = 0;

            for prev in 0..n_lab {
                let s = dp[(t - 1) * n_lab + prev];
                if s <= NEG_INF || !ts.can_follow(ts.labels[prev], ts.labels[cur]) {
                    continue;
                }
                if s > best {
                    best = s;
                    arg = prev;
                }
            }

            if best > NEG_INF {
                dp[t * n_lab + cur] = best + logp[t * n_lab + cur];
                bp[t * n_lab + cur] = arg;
            }
        }
    }

    // a span cannot be left open at the end
    let mut best = NEG_INF;
    let mut last = 0;
    for l in 0..n_lab {
        if matches!(ts.labels[l].kind, Tag::B | Tag::I) {
            continue;
        }
        if dp[(n_tok - 1) * n_lab + l] > best {
            best = dp[(n_tok - 1) * n_lab + l];
            last = l;
        }
    }

    let mut path = vec![0usize; n_tok];
    path[n_tok - 1] = last;
    for t in (1..n_tok).rev() {
        path[t - 1] = bp[t * n_lab + path[t]];
    }

    let mut spans = Vec::new();
    let mut t = 0;
    while t < n_tok {
        let li = ts.labels[path[t]];
        if matches!(li.kind, Tag::B | Tag::S) {
            let mut end = t;
            while !matches!(ts.labels[path[end]].kind, Tag::E | Tag::S) {
                end += 1;
            }

            let sum: f32 = (t..=end).map(|i| logp[i * n_lab + path[i]]).sum();
            spans.push(Span {
                tok_beg: t,
                tok_end: end,
                ty: li.ty,
                score: (sum / (end - t + 1) as f32).exp(),
            });
            t = end;
        }
        t += 1;
    }

    spans
}

/// Byte range of a span in the original text. A token's offsets carry its leading space, which
/// is not part of the entity.
pub fn span_range(sp: &Span, offsets: &[(usize, usize)], text: &str) -> (usize, usize) {
    let (mut beg, end) = (offsets[sp.tok_beg].0, offsets[sp.tok_end].1);
    let bytes = text.as_bytes();
    while beg < end && bytes[beg] == b' ' {
        beg += 1;
    }
    (beg, end)
}

pub fn redact(spans: &[Span], offsets: &[(usize, usize)], text: &str, ts: &TagSet) -> String {
    let mut out = String::new();
    let mut pos = 0;

    for sp in spans {
        let (beg, end) = span_range(sp, offsets, text);

        out.push_str(&text[pos..beg]);
        out.push('[');
        out.push_str(&ts.types[sp.ty]);
        out.push(']');
        pos = end;
    }

    out.push_str(&text[pos..]);
    out
}
