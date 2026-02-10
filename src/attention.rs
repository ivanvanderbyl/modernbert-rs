use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::prelude::*;

use crate::config::ModernBertConfig;
use crate::rope::{self, SharedRopeCache};

#[derive(Module, Debug)]
pub struct MultiHeadSelfAttention<B: Backend> {
    pub q_proj: Linear<B>,
    pub k_proj: Linear<B>,
    pub v_proj: Linear<B>,
    pub out_proj: Linear<B>,
    dropout: Dropout,
    #[module(skip)]
    num_heads: usize,
    #[module(skip)]
    head_dim: usize,
    #[module(skip)]
    rope_cache: SharedRopeCache<B>,
}

impl ModernBertConfig {
    pub fn init_attention<B: Backend>(&self, device: &B::Device) -> MultiHeadSelfAttention<B> {
        let h = self.hidden_size;
        let linear = |device: &B::Device| LinearConfig::new(h, h).with_bias(false).init(device);

        MultiHeadSelfAttention {
            q_proj: linear(device),
            k_proj: linear(device),
            v_proj: linear(device),
            out_proj: linear(device),
            dropout: DropoutConfig::new(self.attention_dropout).init(),
            num_heads: self.num_heads,
            head_dim: self.head_dim(),
            rope_cache: rope::new_shared_rope_cache(),
        }
    }
}

impl<B: Backend> MultiHeadSelfAttention<B> {
    pub fn forward(
        &self,
        x: Tensor<B, 3>,
        pad_mask: Tensor<B, 2, Bool>,
        is_global: bool,
        local_window: usize,
        rope_theta: f64,
    ) -> Tensor<B, 3> {
        let [batch, seq_len, _hidden] = x.dims();
        let device = x.device();

        let q = self.q_proj.forward(x.clone());
        let k = self.k_proj.forward(x.clone());
        let v = self.v_proj.forward(x);

        let q = q.reshape([batch, seq_len, self.num_heads, self.head_dim]);
        let k = k.reshape([batch, seq_len, self.num_heads, self.head_dim]);
        let v = v.reshape([batch, seq_len, self.num_heads, self.head_dim]);

        let mut cache = self.rope_cache.lock().unwrap();
        let q =
            rope::apply_rope_cached(q, seq_len, rope_theta, self.head_dim, &device, &mut cache);
        let k =
            rope::apply_rope_cached(k, seq_len, rope_theta, self.head_dim, &device, &mut cache);
        drop(cache);

        let q = q.swap_dims(1, 2);
        let k = k.swap_dims(1, 2);
        let v = v.swap_dims(1, 2);

        let scale = (self.head_dim as f64).sqrt();
        let scores = q.matmul(k.transpose()) / scale;

        let scores = self.apply_masks(scores, &pad_mask, is_global, local_window, seq_len);

        let attn = burn::tensor::activation::softmax(scores, 3);
        let attn = self.dropout.forward(attn);

        let context = attn.matmul(v);

        let context =
            context
                .swap_dims(1, 2)
                .reshape([batch, seq_len, self.num_heads * self.head_dim]);

        self.out_proj.forward(context)
    }

    fn apply_masks(
        &self,
        scores: Tensor<B, 4>,
        pad_mask: &Tensor<B, 2, Bool>,
        is_global: bool,
        local_window: usize,
        seq_len: usize,
    ) -> Tensor<B, 4> {
        let device = scores.device();
        let [batch, _n, _s, _t] = scores.dims();

        let pad_mask_expanded = pad_mask
            .clone()
            .unsqueeze_dim::<3>(1)
            .unsqueeze_dim::<4>(2)
            .expand([batch, self.num_heads, seq_len, seq_len]);

        let large_neg: f32 = -1e9;

        let scores = scores.mask_fill(pad_mask_expanded.bool_not(), large_neg);

        if is_global {
            return scores;
        }

        let positions: Vec<f32> = (0..seq_len).map(|i| i as f32).collect();
        let row_pos =
            Tensor::<B, 1>::from_floats(positions.as_slice(), &device).reshape([seq_len, 1]);
        let col_pos =
            Tensor::<B, 1>::from_floats(positions.as_slice(), &device).reshape([1, seq_len]);

        let distance = (row_pos - col_pos).abs();
        let window_mask = distance
            .lower_equal_elem(local_window as f32)
            .unsqueeze_dim::<3>(0)
            .unsqueeze_dim::<4>(1)
            .expand([batch, self.num_heads, seq_len, seq_len]);

        scores.mask_fill(window_mask.bool_not(), large_neg)
    }
}
