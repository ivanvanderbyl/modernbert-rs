use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::prelude::*;
use burn::tensor::activation::gelu;

use crate::config::ModernBertConfig;

#[derive(Module, Debug)]
pub struct GeGluFfn<B: Backend> {
    up_proj: Linear<B>,
    down_proj: Linear<B>,
    dropout: Dropout,
    intermediate_size: usize,
}

impl ModernBertConfig {
    pub fn init_ffn<B: Backend>(&self, device: &B::Device) -> GeGluFfn<B> {
        let expansion = self.glu_expansion_size();

        let up_proj = LinearConfig::new(self.hidden_size, expansion)
            .with_bias(false)
            .init(device);

        let down_proj = LinearConfig::new(self.intermediate_size, self.hidden_size)
            .with_bias(false)
            .init(device);

        let dropout = DropoutConfig::new(self.mlp_dropout).init();

        GeGluFfn {
            up_proj,
            down_proj,
            dropout,
            intermediate_size: self.intermediate_size,
        }
    }
}

impl<B: Backend> GeGluFfn<B> {
    pub fn forward(&self, x: Tensor<B, 3>) -> Tensor<B, 3> {
        let [batch, seq_len, _hidden] = x.dims();
        let u = self.up_proj.forward(x);

        let gate = u
            .clone()
            .slice([0..batch, 0..seq_len, 0..self.intermediate_size]);
        let value = u.slice([
            0..batch,
            0..seq_len,
            self.intermediate_size..(self.intermediate_size * 2),
        ]);

        let gate = gelu(gate);
        let y = gate * value;

        let y = self.down_proj.forward(y);
        self.dropout.forward(y)
    }
}
