use burn::nn::{LayerNorm, LayerNormConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::gelu;

use crate::config::ModernBertConfig;
use crate::embedding::ModernBertEmbedding;
use crate::encoder::ModernBertEncoder;

#[derive(Debug)]
pub struct ModernBertOutput<B: Backend> {
    pub hidden_states: Tensor<B, 3>,
}

#[derive(Module, Debug)]
pub struct ModernBertModel<B: Backend> {
    pub embedding: ModernBertEmbedding<B>,
    pub encoder: ModernBertEncoder<B>,
    pub final_norm: LayerNorm<B>,
}

impl ModernBertConfig {
    pub fn init_model<B: Backend>(&self, device: &B::Device) -> ModernBertModel<B> {
        let embedding = self.init_embedding(device);
        let encoder = self.init_encoder(device);
        let final_norm = LayerNormConfig::new(self.hidden_size)
            .with_epsilon(self.norm_eps)
            .init(device);

        ModernBertModel {
            embedding,
            encoder,
            final_norm,
        }
    }
}

impl<B: Backend> ModernBertModel<B> {
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2, Int>,
        attention_mask: Tensor<B, 2, Bool>,
    ) -> ModernBertOutput<B> {
        let x = self.embedding.forward(input_ids);
        let x = self.encoder.forward(x, attention_mask);
        let x = self.final_norm.forward(x);
        ModernBertOutput { hidden_states: x }
    }
}

#[derive(Module, Debug)]
pub struct ModernBertForMaskedLm<B: Backend> {
    pub bert: ModernBertModel<B>,
    pub dense: Linear<B>,
    pub norm: LayerNorm<B>,
    pub decoder: Linear<B>,
}

impl ModernBertConfig {
    pub fn init_masked_lm<B: Backend>(&self, device: &B::Device) -> ModernBertForMaskedLm<B> {
        let bert = self.init_model(device);
        let dense = LinearConfig::new(self.hidden_size, self.hidden_size)
            .with_bias(false)
            .init(device);
        let norm = LayerNormConfig::new(self.hidden_size)
            .with_epsilon(self.norm_eps)
            .init(device);
        let decoder = LinearConfig::new(self.hidden_size, self.vocab_size)
            .with_bias(true)
            .init(device);

        ModernBertForMaskedLm {
            bert,
            dense,
            norm,
            decoder,
        }
    }
}

impl<B: Backend> ModernBertForMaskedLm<B> {
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2, Int>,
        attention_mask: Tensor<B, 2, Bool>,
    ) -> Tensor<B, 3> {
        let output = self.bert.forward(input_ids, attention_mask);
        let x = self.dense.forward(output.hidden_states);
        let x = gelu(x);
        let x = self.norm.forward(x);
        self.decoder.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct ModernBertForSequenceClassification<B: Backend> {
    pub bert: ModernBertModel<B>,
    pub classifier: Linear<B>,
}

impl ModernBertConfig {
    pub fn init_sequence_classification<B: Backend>(
        &self,
        device: &B::Device,
    ) -> ModernBertForSequenceClassification<B> {
        let bert = self.init_model(device);
        let classifier = LinearConfig::new(self.hidden_size, self.num_labels)
            .with_bias(false)
            .init(device);

        ModernBertForSequenceClassification { bert, classifier }
    }
}

impl<B: Backend> ModernBertForSequenceClassification<B> {
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2, Int>,
        attention_mask: Tensor<B, 2, Bool>,
    ) -> Tensor<B, 2> {
        let output = self.bert.forward(input_ids, attention_mask.clone());
        let mask_f = attention_mask.float().unsqueeze_dim::<3>(2);
        let [batch, _seq, hidden] = output.hidden_states.dims();
        let sum = (output.hidden_states * mask_f.clone()).sum_dim(1);
        let count = mask_f.sum_dim(1).clamp_min(1e-9);
        let pooled = (sum / count).reshape([batch, hidden]);
        self.classifier.forward(pooled)
    }
}

#[derive(Module, Debug)]
pub struct ModernBertForTokenClassification<B: Backend> {
    pub bert: ModernBertModel<B>,
    pub classifier: Linear<B>,
}

impl ModernBertConfig {
    pub fn init_token_classification<B: Backend>(
        &self,
        device: &B::Device,
    ) -> ModernBertForTokenClassification<B> {
        let bert = self.init_model(device);
        let classifier = LinearConfig::new(self.hidden_size, self.num_labels)
            .with_bias(false)
            .init(device);

        ModernBertForTokenClassification { bert, classifier }
    }
}

impl<B: Backend> ModernBertForTokenClassification<B> {
    pub fn forward(
        &self,
        input_ids: Tensor<B, 2, Int>,
        attention_mask: Tensor<B, 2, Bool>,
    ) -> Tensor<B, 3> {
        let output = self.bert.forward(input_ids, attention_mask);
        self.classifier.forward(output.hidden_states)
    }
}
