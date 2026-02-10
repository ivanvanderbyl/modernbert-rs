use burn::nn::{Dropout, DropoutConfig, LayerNorm, LayerNormConfig};
use burn::prelude::*;

use crate::attention::MultiHeadSelfAttention;
use crate::config::ModernBertConfig;
use crate::ffn::GeGluFfn;

#[derive(Module, Debug)]
pub struct EncoderLayer<B: Backend> {
    pub attn_norm: LayerNorm<B>,
    pub attn: MultiHeadSelfAttention<B>,
    pub ffn_norm: LayerNorm<B>,
    pub ffn: GeGluFfn<B>,
    dropout: Dropout,
    #[module(skip)]
    layer_idx: usize,
    #[module(skip)]
    is_global: bool,
    #[module(skip)]
    local_window: usize,
    #[module(skip)]
    rope_theta: f64,
}

impl ModernBertConfig {
    pub fn init_encoder_layer<B: Backend>(
        &self,
        layer_idx: usize,
        device: &B::Device,
    ) -> EncoderLayer<B> {
        let norm = || {
            LayerNormConfig::new(self.hidden_size)
                .with_epsilon(self.norm_eps)
                .init(device)
        };

        EncoderLayer {
            attn_norm: norm(),
            attn: self.init_attention(device),
            ffn_norm: norm(),
            ffn: self.init_ffn(device),
            dropout: DropoutConfig::new(self.attention_dropout).init(),
            layer_idx,
            is_global: self.is_global_layer(layer_idx),
            local_window: self.local_attention_window,
            rope_theta: self.rope_theta_for_layer(layer_idx),
        }
    }
}

impl<B: Backend> EncoderLayer<B> {
    pub fn forward(&self, x: Tensor<B, 3>, pad_mask: Tensor<B, 2, Bool>) -> Tensor<B, 3> {
        let skip_attn_norm = self.layer_idx == 0;

        let h = if skip_attn_norm {
            x.clone()
        } else {
            self.attn_norm.forward(x.clone())
        };

        let a = self.attn.forward(
            h,
            pad_mask,
            self.is_global,
            self.local_window,
            self.rope_theta,
        );
        let x = x + self.dropout.forward(a);

        let h = self.ffn_norm.forward(x.clone());
        let f = self.ffn.forward(h);
        x + self.dropout.forward(f)
    }
}

#[derive(Module, Debug)]
pub struct ModernBertEncoder<B: Backend> {
    pub layers: Vec<EncoderLayer<B>>,
}

impl ModernBertConfig {
    pub fn init_encoder<B: Backend>(&self, device: &B::Device) -> ModernBertEncoder<B> {
        let layers = (0..self.num_layers)
            .map(|i| self.init_encoder_layer(i, device))
            .collect();

        ModernBertEncoder { layers }
    }
}

impl<B: Backend> ModernBertEncoder<B> {
    pub fn forward(&self, mut x: Tensor<B, 3>, pad_mask: Tensor<B, 2, Bool>) -> Tensor<B, 3> {
        for layer in &self.layers {
            x = layer.forward(x, pad_mask.clone());
        }
        x
    }
}
