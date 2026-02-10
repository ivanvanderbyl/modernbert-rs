use std::sync::Arc;

use burn::prelude::*;

use crate::data::tokenizer::{Encoded, Tokenizer};

#[derive(Debug, Clone)]
pub struct MlmBatch<B: Backend> {
    pub input_ids: Tensor<B, 2, Int>,
    pub attention_mask: Tensor<B, 2, Bool>,
    pub labels: Tensor<B, 2, Int>,
}

pub struct MlmBatcher {
    tokenizer: Arc<dyn Tokenizer>,
    max_seq_len: usize,
    mask_prob: f64,
}

impl MlmBatcher {
    pub fn new(tokenizer: Arc<dyn Tokenizer>, max_seq_len: usize, mask_prob: f64) -> Self {
        Self {
            tokenizer,
            max_seq_len,
            mask_prob,
        }
    }

    pub fn batch<B: Backend>(&self, texts: &[String], device: &B::Device) -> MlmBatch<B> {
        let encoded: Vec<Encoded> = texts
            .iter()
            .map(|t| self.tokenizer.encode(t, self.max_seq_len))
            .collect();

        let batch_size = encoded.len();
        let total = batch_size * self.max_seq_len;

        let input_ids_flat: Vec<i64> = encoded
            .iter()
            .flat_map(|e| e.input_ids.iter().map(|&id| id as i64))
            .collect();

        let attention_mask_flat: Vec<bool> = encoded
            .iter()
            .flat_map(|e| e.attention_mask.iter().map(|&m| m != 0))
            .collect();

        let (masked_ids, labels) =
            self.apply_mlm_masking_cpu(&input_ids_flat, &attention_mask_flat, batch_size);

        let input_ids =
            Tensor::<B, 1, Int>::from_data(TensorData::new(masked_ids, [total]), device)
                .reshape([batch_size, self.max_seq_len]);

        let attention_mask =
            Tensor::<B, 1, Bool>::from_data(TensorData::new(attention_mask_flat, [total]), device)
                .reshape([batch_size, self.max_seq_len]);

        let labels = Tensor::<B, 1, Int>::from_data(TensorData::new(labels, [total]), device)
            .reshape([batch_size, self.max_seq_len]);

        MlmBatch {
            input_ids,
            attention_mask,
            labels,
        }
    }

    fn apply_mlm_masking_cpu(
        &self,
        input_ids: &[i64],
        attention_mask: &[bool],
        batch_size: usize,
    ) -> (Vec<i64>, Vec<i64>) {
        let seq_len = self.max_seq_len;
        let ignore_index: i64 = -100;

        let pad = self.tokenizer.pad_id() as i64;
        let cls = self.tokenizer.cls_id() as i64;
        let sep = self.tokenizer.sep_id() as i64;
        let mask_tok = self.tokenizer.mask_id() as i64;
        let vocab = self.tokenizer.vocab_size() as u32;

        let mut masked_ids = input_ids.to_vec();
        let mut labels = vec![ignore_index; input_ids.len()];

        for b in 0..batch_size {
            for s in 0..seq_len {
                let idx = b * seq_len + s;
                let token_id = input_ids[idx];

                if !attention_mask[idx] || token_id == cls || token_id == sep || token_id == pad {
                    continue;
                }

                let r: f64 = rand::random();
                if r < self.mask_prob {
                    labels[idx] = token_id;
                    let action: f64 = rand::random();
                    if action < 0.8 {
                        masked_ids[idx] = mask_tok;
                    } else if action < 0.9 {
                        masked_ids[idx] = (rand::random::<u32>() % vocab) as i64;
                    }
                }
            }
        }

        (masked_ids, labels)
    }
}
