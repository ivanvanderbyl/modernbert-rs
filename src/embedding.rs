use burn::nn::{Dropout, DropoutConfig, Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig};
use burn::prelude::*;

use crate::config::ModernBertConfig;

#[derive(Module, Debug)]
pub struct ModernBertEmbedding<B: Backend> {
    pub token_embedding: Embedding<B>,
    pub norm: LayerNorm<B>,
    dropout: Dropout,
}

impl ModernBertConfig {
    pub fn init_embedding<B: Backend>(&self, device: &B::Device) -> ModernBertEmbedding<B> {
        let token_embedding = EmbeddingConfig::new(self.vocab_size, self.hidden_size).init(device);

        let norm = LayerNormConfig::new(self.hidden_size)
            .with_epsilon(self.norm_eps)
            .init(device);

        let dropout = DropoutConfig::new(self.embedding_dropout).init();

        ModernBertEmbedding {
            token_embedding,
            norm,
            dropout,
        }
    }
}

impl<B: Backend> ModernBertEmbedding<B> {
    pub fn forward(&self, input_ids: Tensor<B, 2, Int>) -> Tensor<B, 3> {
        let x = self.token_embedding.forward(input_ids);
        let x = self.norm.forward(x);
        self.dropout.forward(x)
    }
}
