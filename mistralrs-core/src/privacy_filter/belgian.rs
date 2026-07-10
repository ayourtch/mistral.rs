//! Checksum-validated detectors for Belgian structured identifiers, to run alongside the model:
//! it catches formats the model types coarsely (NISS -> phone/date), and closes gaps the model
//! misses (French-context VAT). Checksum validation is what keeps false positives near zero, so a
//! random 10/11-digit string is not flagged. Pure Rust, no deps, so it also ports to wasm.

/// A validated Belgian identifier and its byte range in the source text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BeSpan {
    pub begin: usize,
    pub end: usize,
    pub kind: &'static str,
}

pub const NATIONAL_NUMBER: &str = "be_national_number";
pub const IBAN: &str = "be_iban";
pub const VAT: &str = "be_vat";

fn mod97(digits: &str) -> u64 {
    digits
        .bytes()
        .fold(0u64, |r, c| (r * 10 + u64::from(c - b'0')) % 97)
}

/// NISS / Rijksregisternummer: 11 digits, checksum over the first 9, with the post-2000 variant
/// prefixing a `2` before the modulus.
fn niss_ok(d: &str) -> bool {
    if d.len() != 11 {
        return false;
    }
    let base: u64 = d[..9].parse().unwrap_or(u64::MAX);
    if base == u64::MAX {
        return false;
    }
    let chk: u64 = d[9..].parse().unwrap_or(u64::MAX);
    chk == 97 - base % 97 || chk == 97 - (2_000_000_000 + base) % 97
}

/// BTW/TVA: 10 digits starting 0 or 1, last two are `97 - (first 8 mod 97)`.
fn vat_ok(d: &str) -> bool {
    if d.len() != 10 || (d.as_bytes()[0] != b'0' && d.as_bytes()[0] != b'1') {
        return false;
    }
    let base: u64 = d[..8].parse().unwrap_or(u64::MAX);
    let chk: u64 = d[8..].parse().unwrap_or(u64::MAX);
    base != u64::MAX && chk != u64::MAX && chk == 97 - base % 97
}

/// Belgian IBAN: `BE` + 14 digits, standard mod-97 == 1 with the country moved to the end.
fn iban_ok(digits14: &str) -> bool {
    if digits14.len() != 14 {
        return false;
    }
    // rest(12) + BE(11,14) + check(2)
    let moved = format!("{}1114{}", &digits14[2..], &digits14[..2]);
    mod97(&moved) == 1
}

fn only_digits(s: &str) -> String {
    s.chars().filter(char::is_ascii_digit).collect()
}

/// A maximal run of digits and in-number separators starting at `i`. A space extends the run only
/// when a digit follows, so grouped numbers (`5390 0754`) stay whole while a number at the end of a
/// sentence does not swallow the next word.
fn read_run(b: &[u8], mut i: usize) -> usize {
    while i < b.len() {
        match b[i] {
            c if c.is_ascii_digit() => i += 1,
            b'.' | b'-' | b'/' => i += 1,
            b' ' if i + 1 < b.len() && b[i + 1].is_ascii_digit() => i += 1,
            _ => break,
        }
    }
    i
}

fn trim_end(b: &[u8], beg: usize, mut end: usize) -> usize {
    while end > beg && !b[end - 1].is_ascii_digit() {
        end -= 1;
    }
    end
}

fn is_be(b: &[u8], i: usize) -> bool {
    i + 1 < b.len() && b[i] | 0x20 == b'b' && b[i + 1] | 0x20 == b'e'
}

/// Scan text for validated Belgian identifiers. Spans are non-overlapping and left-to-right.
pub fn detect(text: &str) -> Vec<BeSpan> {
    let b = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;

    while i < b.len() {
        // BE-prefixed: IBAN (14 digits) or VAT (10 digits)
        if is_be(b, i) {
            let mut j = i + 2;
            if j < b.len() && b[j] == b' ' && j + 1 < b.len() && b[j + 1].is_ascii_digit() {
                j += 1;
            }
            if j < b.len() && b[j].is_ascii_digit() {
                let end = read_run(b, j);
                let d = only_digits(&text[j..end]);
                if d.len() == 14 && iban_ok(&d) {
                    out.push(BeSpan {
                        begin: i,
                        end: trim_end(b, i, end),
                        kind: IBAN,
                    });
                    i = end;
                    continue;
                }
                if d.len() == 10 && vat_ok(&d) {
                    out.push(BeSpan {
                        begin: i,
                        end: trim_end(b, i, end),
                        kind: VAT,
                    });
                    i = end;
                    continue;
                }
            }
        }

        // bare number at a boundary: NISS (11) or VAT (10)
        let boundary = i == 0 || !matches!(b[i - 1], b'0'..=b'9' | b'.' | b'-' | b'/');
        if boundary && b[i].is_ascii_digit() {
            let end = read_run(b, i);
            let d = only_digits(&text[i..end]);
            let kind = if d.len() == 11 && niss_ok(&d) {
                Some(NATIONAL_NUMBER)
            } else if d.len() == 10 && vat_ok(&d) {
                Some(VAT)
            } else {
                None
            };
            if let Some(kind) = kind {
                out.push(BeSpan {
                    begin: i,
                    end: trim_end(b, i, end),
                    kind,
                });
                i = end;
                continue;
            }
        }

        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(text: &str) -> Vec<(&'static str, &str)> {
        detect(text)
            .into_iter()
            .map(|s| (s.kind, &text[s.begin..s.end]))
            .collect()
    }

    #[test]
    fn niss_variants() {
        // base 850730033, checksum 97 - (850730033 mod 97) = 28
        assert_eq!(
            kinds("nr 85.07.30-033.28 ok"),
            vec![(NATIONAL_NUMBER, "85.07.30-033.28")]
        );
        assert_eq!(
            kinds("nr 85073003328 ok"),
            vec![(NATIONAL_NUMBER, "85073003328")]
        );
    }

    #[test]
    fn iban_grouped_and_plain() {
        assert_eq!(
            kinds("naar BE68 5390 0754 7034 vandaag"),
            vec![(IBAN, "BE68 5390 0754 7034")]
        );
        assert_eq!(
            kinds("naar BE68539007547034."),
            vec![(IBAN, "BE68539007547034")]
        );
    }

    #[test]
    fn french_vat_the_model_missed() {
        assert_eq!(
            kinds("Le numero de TVA de la societe est BE 0456.789.133."),
            vec![(VAT, "BE 0456.789.133")]
        );
        // bare, no BE prefix
        assert_eq!(kinds("BTW 0456.789.133 ok"), vec![(VAT, "0456.789.133")]);
    }

    #[test]
    fn checksum_rejects_non_identifiers() {
        // a phone (10 digits, bad VAT checksum) is not flagged
        assert!(detect("bel me op 0475 98 76 54 aub").is_empty());
        // a 16-digit card is neither IBAN nor VAT/NISS
        assert!(detect("card 4111 1111 1111 1111 exp").is_empty());
        // wrong NISS checksum
        assert!(detect("nr 85.07.30-033.62 no").is_empty());
    }

    #[test]
    fn does_not_swallow_following_words() {
        let sp = &detect("ik woon in Gent, nr 85073003328 en bel later")[0];
        assert_eq!(
            &"ik woon in Gent, nr 85073003328 en bel later"[sp.begin..sp.end],
            "85073003328"
        );
    }
}
