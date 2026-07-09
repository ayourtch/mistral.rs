use std::collections::HashMap;

use serde::Deserialize;

fn default_beta_fast() -> f64 {
    32.0
}

fn default_beta_slow() -> f64 {
    1.0
}

fn default_truncate() -> bool {
    true
}

/// `rope_parameters` in config.json. Note this model sets `truncate: false`, which changes the
/// YaRN correction range from the rounded (floor/ceil) one most implementations assume.
#[derive(Debug, Clone, Deserialize)]
pub struct RopeParameters {
    pub rope_theta: f64,
    pub factor: f64,
    pub original_max_position_embeddings: usize,
    #[serde(default = "default_beta_fast")]
    pub beta_fast: f64,
    #[serde(default = "default_beta_slow")]
    pub beta_slow: f64,
    #[serde(default = "default_truncate")]
    pub truncate: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub num_local_experts: usize,
    pub num_experts_per_tok: usize,
    /// A token attends to any other token with `abs(i - j) <= sliding_window`.
    pub sliding_window: usize,
    pub rms_norm_eps: f64,
    pub rope_parameters: RopeParameters,
    pub id2label: HashMap<String, String>,
}

impl Config {
    pub fn num_labels(&self) -> usize {
        self.id2label.len()
    }

    /// Labels ordered by id, as the classification head emits them.
    pub fn labels(&self) -> Vec<String> {
        let mut out = vec![String::new(); self.num_labels()];
        for (k, v) in &self.id2label {
            let idx: usize = k.parse().expect("id2label key is not an integer");
            out[idx] = v.clone();
        }
        out
    }

    /// A token's receptive field is `num_hidden_layers` stacked windows.
    pub fn halo(&self) -> usize {
        self.num_hidden_layers * self.sliding_window
    }
}
