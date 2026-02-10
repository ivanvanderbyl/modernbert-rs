use burn::prelude::*;
use burn::tensor::activation::log_softmax;

use crate::model::ModernBertForMaskedLm;

pub fn compute_mlm_loss<B: Backend>(
    logits: Tensor<B, 3>,
    labels: Tensor<B, 2, Int>,
) -> Tensor<B, 1> {
    let [batch, seq_len, vocab_size] = logits.dims();

    let logits_2d = logits.reshape([batch * seq_len, vocab_size]);
    let labels_1d = labels.reshape([batch * seq_len]);

    let valid_mask = labels_1d.clone().not_equal_elem(-100_i64);
    let valid_mask_float: Tensor<B, 1> = valid_mask.float();
    let valid_count = valid_mask_float.clone().sum();

    let labels_clamped = labels_1d.clamp_min(0);

    let log_probs = log_softmax(logits_2d, 1);

    let labels_2d = labels_clamped.unsqueeze_dim::<2>(1);
    let picked = log_probs.gather(1, labels_2d);
    let nll = picked.squeeze_dim::<1>(1).neg();

    let masked_nll = nll * valid_mask_float;
    let loss = masked_nll.sum() / valid_count.clamp_min(1.0);

    loss.unsqueeze()
}

impl<B: Backend> ModernBertForMaskedLm<B> {
    pub fn forward_mlm(
        &self,
        input_ids: Tensor<B, 2, Int>,
        attention_mask: Tensor<B, 2, Bool>,
        labels: Tensor<B, 2, Int>,
    ) -> (Tensor<B, 3>, Tensor<B, 1>) {
        let logits = self.forward(input_ids, attention_mask);
        let loss = compute_mlm_loss(logits.clone(), labels);
        (logits, loss)
    }
}
