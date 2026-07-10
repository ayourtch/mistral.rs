//! In-browser privacy filter: load the quantized GGUF + tokenizer once, then pseudonymize and
//! restore text entirely client-side. No network, no server.

mod model;

use std::collections::HashMap;

use candle_core::{DType, Device, Tensor};
use tokenizers::Tokenizer;
use wasm_bindgen::prelude::*;

use model::{
    decode, detect_belgian, log_softmax, mapping_json, pseudonymize_ranges, restore as restore_text,
    span_range, GgufPrivacyFilter, Pseudonymized, Span, TagSet,
};

/// Attention budget in tokens; a token's receptive field (`n_layer * half_window`) sets the halo,
/// the rest is the per-chunk core, matching the server example.
const BUDGET: usize = 3072;

fn to_js<E: std::fmt::Display>(e: E) -> JsError {
    JsError::new(&e.to_string())
}

#[wasm_bindgen]
pub struct Analyzer {
    model: GgufPrivacyFilter,
    tokenizer: Tokenizer,
    tagset: TagSet,
    n_lab: usize,
    halo: usize,
    core: usize,
}

#[wasm_bindgen]
impl Analyzer {
    /// Load from the GGUF bytes and the tokenizer.json contents (both fetched by the page).
    /// `on_progress(done, total)` is called as each layer is built, so a slow load shows movement.
    #[wasm_bindgen(constructor)]
    pub fn new(
        gguf: Vec<u8>,
        tokenizer_json: &str,
        on_progress: js_sys::Function,
    ) -> Result<Analyzer, JsError> {
        // parse the tokenizer first, while memory is still low: the 27 MB json parse has a large
        // transient working set, and doing it after the model is resident can push a tab over its
        // wasm-memory cap.
        let tokenizer = Tokenizer::from_bytes(tokenizer_json.as_bytes()).map_err(to_js)?;
        let mut cb = |done: usize, total: usize| {
            let _ = on_progress.call2(
                &JsValue::NULL,
                &JsValue::from(done as u32),
                &JsValue::from(total as u32),
            );
        };
        let model = GgufPrivacyFilter::load(&gguf, BUDGET, &Device::Cpu, &mut cb).map_err(to_js)?;
        // the loader copied out everything it needs; free the ~759 MB input now so the final
        // allocations don't have to grow wasm memory past a capped tab's limit (Safari)
        drop(gguf);
        let labels: Vec<String> = model.labels().to_vec();
        let n_lab = labels.len();
        let tagset = TagSet::new(&labels);
        let halo = model.halo();
        let core = BUDGET.saturating_sub(2 * halo).max(1);
        Ok(Analyzer {
            model,
            tokenizer,
            tagset,
            n_lab,
            halo,
            core,
        })
    }

    /// Returns JSON: { obfuscated, mapping, entities, instruction }.
    pub fn pseudonymize(&self, text: &str, be_ids: bool) -> Result<String, JsError> {
        let p = self.obfuscate(text, be_ids).map_err(to_js)?;
        Ok(build_json(&p))
    }
}

impl Analyzer {
    fn analyze(&self, text: &str) -> candle_core::Result<(Vec<Span>, Vec<(usize, usize)>)> {
        let encoding = self
            .tokenizer
            .encode(text, false)
            .map_err(|e| candle_core::Error::Msg(e.to_string()))?;
        let ids: Vec<u32> = encoding.get_ids().to_vec();
        let offsets: Vec<(usize, usize)> = encoding.get_offsets().to_vec();
        let n_tok = ids.len();
        if n_tok == 0 {
            return Ok((Vec::new(), offsets));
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

            let chunk = Tensor::new(&ids[lo..hi], &Device::Cpu)?.unsqueeze(0)?;
            let out = self.model.forward(&chunk)?.to_dtype(DType::F32)?.to_vec2::<f32>()?;
            for i in beg..end {
                let row = &mut logp[i * self.n_lab..(i + 1) * self.n_lab];
                row.copy_from_slice(&out[i - lo]);
                log_softmax(row);
            }
            beg = end;
        }

        Ok((decode(&logp, n_tok, &self.tagset), offsets))
    }

    fn obfuscate(&self, text: &str, be_ids: bool) -> candle_core::Result<Pseudonymized> {
        let (spans, offsets) = self.analyze(text)?;

        let mut ranges: Vec<(usize, usize, String)> = Vec::new();
        let mut pos = 0;
        for sp in &spans {
            let (b, e) = span_range(sp, &offsets, text);
            if b < pos {
                continue;
            }
            ranges.push((b, e, self.tagset.types[sp.ty].clone()));
            pos = e;
        }

        if be_ids {
            let be = detect_belgian(text);
            ranges.retain(|(b, e, _)| !be.iter().any(|s| s.begin < *e && s.end > *b));
            ranges.extend(be.into_iter().map(|s| (s.begin, s.end, s.kind.to_string())));
            ranges.sort_by_key(|&(b, _, _)| b);
        }

        let refs: Vec<(usize, usize, &str)> =
            ranges.iter().map(|(b, e, t)| (*b, *e, t.as_str())).collect();
        Ok(pseudonymize_ranges(&refs, text))
    }
}

fn build_json(p: &Pseudonymized) -> String {
    let entities: Vec<serde_json::Value> = p
        .entities
        .iter()
        .map(|e| {
            serde_json::json!({
                "placeholder": e.placeholder,
                "original": e.original,
                "type": e.ty,
            })
        })
        .collect();
    let mapping: serde_json::Value =
        serde_json::from_str(&mapping_json(&p.entities)).unwrap_or(serde_json::Value::Null);
    serde_json::json!({
        "obfuscated": p.text,
        "mapping": mapping,
        "entities": entities,
        "instruction": p.instruction,
    })
    .to_string()
}

/// Restore is a pure substitution; no model needed. `mapping_json` is the saved placeholder->original.
#[wasm_bindgen]
pub fn restore(text: &str, mapping_json: &str) -> Result<String, JsError> {
    let mapping: HashMap<String, String> = serde_json::from_str(mapping_json).map_err(to_js)?;
    Ok(restore_text(text, &mapping))
}
