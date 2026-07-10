//! openai/privacy-filter: a bidirectional gpt-oss encoder with a BIOES token-classification
//! head over 8 PII types.
//!
//! It differs from gpt-oss in four ways: attention is non-causal with a symmetric window on
//! every layer, rope rotates adjacent pairs rather than halves, the fused `gate_up_proj` is
//! split into concatenated halves rather than interleaved, and the output head is a per-token
//! classifier rather than an lm_head.

mod config;
mod decode;
mod gguf;
mod kernels;
mod model;
mod pseudonymize;

pub use config::{Config, RopeParameters};
pub use decode::{decode, log_softmax, redact, span_range, Label, Span, Tag, TagSet};
pub use gguf::GgufPrivacyFilter;
pub use model::PrivacyFilter;
pub use pseudonymize::{mapping_json, pseudonymize, restore, Entity, Pseudonymized};
