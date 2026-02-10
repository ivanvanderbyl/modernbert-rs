use burn::config::Config;

#[derive(Config, Debug)]
pub struct ModernBertConfig {
    #[config(default = 50368)]
    pub vocab_size: usize,

    #[config(default = 768)]
    pub hidden_size: usize,

    #[config(default = 22)]
    pub num_layers: usize,

    #[config(default = 12)]
    pub num_heads: usize,

    #[config(default = 1152)]
    pub intermediate_size: usize,

    #[config(default = 8192)]
    pub max_position_embeddings: usize,

    #[config(default = 160000.0)]
    pub global_rope_theta: f64,

    #[config(default = 10000.0)]
    pub local_rope_theta: f64,

    #[config(default = 128)]
    pub local_attention_window: usize,

    #[config(default = 3)]
    pub global_attn_every_n_layers: usize,

    #[config(default = 1e-5)]
    pub norm_eps: f64,

    #[config(default = 0.0)]
    pub attention_dropout: f64,

    #[config(default = 0.0)]
    pub embedding_dropout: f64,

    #[config(default = 0.0)]
    pub mlp_dropout: f64,

    #[config(default = 50283)]
    pub pad_token_id: usize,

    #[config(default = 50281)]
    pub cls_token_id: usize,

    #[config(default = 50282)]
    pub sep_token_id: usize,

    #[config(default = 50284)]
    pub mask_token_id: usize,

    #[config(default = 2)]
    pub num_labels: usize,
}

impl ModernBertConfig {
    pub fn base() -> Self {
        Self::new()
    }

    pub fn large() -> Self {
        Self::new()
            .with_hidden_size(1024)
            .with_num_layers(28)
            .with_num_heads(16)
            .with_intermediate_size(2624)
    }

    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        layer_idx.is_multiple_of(self.global_attn_every_n_layers)
    }

    pub fn rope_theta_for_layer(&self, layer_idx: usize) -> f64 {
        if self.is_global_layer(layer_idx) {
            self.global_rope_theta
        } else {
            self.local_rope_theta
        }
    }

    pub fn glu_expansion_size(&self) -> usize {
        self.intermediate_size * 2
    }
}
