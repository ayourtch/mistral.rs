//! Entity-consistent pseudonymization on top of the detected spans. Each distinct entity gets a
//! stable placeholder like `[[PRIVATE_PERSON_1]]`, reused everywhere that exact surface form
//! appears, so a downstream LLM can reason about it coherently. The reverse maps placeholders
//! back to the originals, reproducing the input byte-for-byte.

use std::collections::HashMap;
use std::fmt::Write as _;

use crate::privacy_filter::decode::{span_range, Span, TagSet};

/// Delimiters that wrap every placeholder. The closing pair terminates a token, so no placeholder
/// can be a prefix of another and the reverse scan needs no length juggling.
const OPEN: &str = "[[";
const CLOSE: &str = "]]";

#[derive(Debug, Clone)]
pub struct Entity {
    pub placeholder: String,
    pub original: String,
    /// human-readable PII type, e.g. `private_person`
    pub ty: String,
}

pub struct Pseudonymized {
    /// the document with every entity replaced by its placeholder
    pub text: String,
    /// entities in order of first appearance; the mapping the user keeps to restore later
    pub entities: Vec<Entity>,
    /// ready-to-paste note telling the LLM to leave the placeholders untouched
    pub instruction: String,
}

/// Replace each detected span with a per-entity placeholder. Spans are assumed ordered and
/// non-overlapping, as the Viterbi decode produces them; an overlapping span is skipped.
pub fn pseudonymize(
    spans: &[Span],
    offsets: &[(usize, usize)],
    text: &str,
    ts: &TagSet,
) -> Pseudonymized {
    let mut ranges: Vec<(usize, usize, &str)> = Vec::new();
    let mut pos = 0;
    for sp in spans {
        let (beg, end) = span_range(sp, offsets, text);
        if beg < pos {
            continue;
        }
        ranges.push((beg, end, ts.types[sp.ty].as_str()));
        pos = end;
    }
    pseudonymize_ranges(&ranges, text)
}

/// Pseudonymize from explicit byte ranges each tagged with a type name. Ranges must be sorted by
/// `begin` and non-overlapping; an overlap is skipped. This lets a caller merge detectors (the
/// model plus, say, the Belgian checksum pass) into one span list before placeholders are assigned.
pub fn pseudonymize_ranges(ranges: &[(usize, usize, &str)], text: &str) -> Pseudonymized {
    let mut out = String::with_capacity(text.len());
    let mut pos = 0;
    let mut seen: HashMap<(&str, &str), usize> = HashMap::new();
    let mut per_type: HashMap<&str, usize> = HashMap::new();
    let mut entities: Vec<Entity> = Vec::new();

    for &(beg, end, ty) in ranges {
        if beg < pos {
            continue;
        }
        let surface = &text[beg..end];
        out.push_str(&text[pos..beg]);

        let idx = *seen.entry((ty, surface)).or_insert_with(|| {
            let c = per_type.entry(ty).or_insert(0);
            *c += 1;
            let placeholder = format!("{OPEN}{}_{}{CLOSE}", ty.to_uppercase(), *c);
            entities.push(Entity {
                placeholder,
                original: surface.to_string(),
                ty: ty.to_string(),
            });
            entities.len() - 1
        });

        out.push_str(&entities[idx].placeholder);
        pos = end;
    }
    out.push_str(&text[pos..]);

    let instruction = instruction(&entities);
    Pseudonymized {
        text: out,
        entities,
        instruction,
    }
}

fn instruction(entities: &[Entity]) -> String {
    if entities.is_empty() {
        return String::new();
    }
    let mut s = String::from(
        "The text below has had private information replaced with placeholder tokens of the form \
         [[TYPE_N]]. Treat each token as an opaque identifier: do not translate, expand, split, \
         reformat, or remove it, and reproduce it verbatim wherever you refer to that item.\n\n\
         Placeholders used:\n",
    );
    for e in entities {
        let _ = writeln!(s, "  {}", e.placeholder);
    }
    s
}

/// Swap every `[[...]]` token back to its original. A single left-to-right pass: on `[[` we read
/// to the next `]]` and, if that exact token is in the mapping, emit its original; anything not in
/// the mapping is copied through untouched, so stray brackets in the model's reply are safe.
pub fn restore(text: &str, mapping: &HashMap<String, String>) -> String {
    let bytes = text.as_bytes();
    let mut out = String::with_capacity(text.len());
    let mut i = 0;

    while i < text.len() {
        if bytes[i] == b'[' && text[i..].starts_with(OPEN) {
            if let Some(rel) = text[i + OPEN.len()..].find(CLOSE) {
                let close = i + OPEN.len() + rel + CLOSE.len();
                let token = &text[i..close];
                if let Some(original) = mapping.get(token) {
                    out.push_str(original);
                    i = close;
                    continue;
                }
            }
        }
        let ch = text[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// The placeholder->original map the user keeps, as pretty JSON in first-appearance order. Built
/// by hand so the order survives (a serde_json object would sort the keys).
pub fn mapping_json(entities: &[Entity]) -> String {
    if entities.is_empty() {
        return "{}".to_string();
    }
    let mut s = String::from("{\n");
    for (i, e) in entities.iter().enumerate() {
        let k = serde_json::to_string(&e.placeholder).unwrap();
        let v = serde_json::to_string(&e.original).unwrap();
        let comma = if i + 1 < entities.len() { "," } else { "" };
        let _ = writeln!(s, "  {k}: {v}{comma}");
    }
    s.push('}');
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::privacy_filter::decode::Span;

    fn person_tagset() -> TagSet {
        TagSet::new(&[
            "O".to_string(),
            "B-private_person".to_string(),
            "E-private_person".to_string(),
            "S-private_phone".to_string(),
        ])
    }

    fn span(tok_beg: usize, tok_end: usize, ty: usize) -> Span {
        Span {
            tok_beg,
            tok_end,
            ty,
            score: 1.0,
        }
    }

    #[test]
    fn same_surface_shares_placeholder_distinct_do_not() {
        let ts = person_tagset();
        let text = "Andrew met Andrew and Mike";
        let offsets = vec![(0, 6), (7, 10), (11, 17), (18, 21), (22, 26)];
        let spans = vec![span(0, 0, 0), span(2, 2, 0), span(4, 4, 0)];

        let p = pseudonymize(&spans, &offsets, text, &ts);
        assert_eq!(
            p.text,
            "[[PRIVATE_PERSON_1]] met [[PRIVATE_PERSON_1]] and [[PRIVATE_PERSON_2]]"
        );
        assert_eq!(p.entities.len(), 2);
        assert_eq!(p.entities[0].original, "Andrew");
        assert_eq!(p.entities[1].original, "Mike");
    }

    #[test]
    fn counters_are_per_type() {
        let ts = person_tagset();
        let text = "Mike on 555-0134";
        let offsets = vec![(0, 4), (5, 7), (8, 16)];
        let spans = vec![span(0, 0, 0), span(2, 2, 1)];

        let p = pseudonymize(&spans, &offsets, text, &ts);
        assert_eq!(p.text, "[[PRIVATE_PERSON_1]] on [[PRIVATE_PHONE_1]]");
    }

    #[test]
    fn roundtrip_is_lossless() {
        let ts = person_tagset();
        let text = "Andrew met Andrew and Mike";
        let offsets = vec![(0, 6), (7, 10), (11, 17), (18, 21), (22, 26)];
        let spans = vec![span(0, 0, 0), span(2, 2, 0), span(4, 4, 0)];

        let p = pseudonymize(&spans, &offsets, text, &ts);
        let mapping: HashMap<String, String> = p
            .entities
            .iter()
            .map(|e| (e.placeholder.clone(), e.original.clone()))
            .collect();
        assert_eq!(restore(&p.text, &mapping), text);
    }

    #[test]
    fn restore_leaves_unknown_brackets_and_prefixes_alone() {
        let mut mapping = HashMap::new();
        mapping.insert("[[PRIVATE_PERSON_1]]".to_string(), "Andrew".to_string());
        mapping.insert("[[PRIVATE_PERSON_10]]".to_string(), "Mike".to_string());
        let reply = "Dear [[PRIVATE_PERSON_1]] and [[PRIVATE_PERSON_10]], see [[UNKNOWN]] too.";
        assert_eq!(
            restore(reply, &mapping),
            "Dear Andrew and Mike, see [[UNKNOWN]] too."
        );
    }

    #[test]
    fn empty_input_has_no_instruction() {
        let ts = person_tagset();
        let p = pseudonymize(&[], &[], "nothing private here", &ts);
        assert_eq!(p.text, "nothing private here");
        assert!(p.entities.is_empty());
        assert!(p.instruction.is_empty());
        assert_eq!(mapping_json(&p.entities), "{}");
    }
}
