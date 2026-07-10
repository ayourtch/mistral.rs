//! The privacy-filter GGUF model, extracted for wasm: CPU-only, serial (no rayon), and loaded
//! from an in-memory byte slice rather than a file. Adapted from mistralrs-core/src/privacy_filter.
#![allow(dead_code)] // the kernels are shared with the safetensors path; the gguf build uses a subset

mod belgian;
mod decode;
mod gguf;
mod kernels;
mod pseudonymize;

pub use belgian::detect as detect_belgian;
pub use decode::{decode, log_softmax, span_range, Span, TagSet};
pub use gguf::GgufPrivacyFilter;
pub use pseudonymize::{mapping_json, pseudonymize_ranges, restore, Pseudonymized};
