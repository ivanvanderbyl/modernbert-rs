#![allow(clippy::excessive_precision)]

use burn::prelude::*;

type B = modernbert_rs::MyBackend;

fn compare(name: &str, rust: &[f32], python: &[f32], tol: f32) -> f32 {
    let max_diff: f32 = rust
        .iter()
        .zip(python.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let status = if max_diff < tol { "PASS" } else { "FAIL" };
    println!("{:40} {} (max_diff={:.2e})", name, status, max_diff);
    if max_diff >= tol {
        println!("  Rust:   {:?}", rust);
        println!("  Python: {:?}", python);
    }
    max_diff
}

fn slice8<B: burn::tensor::backend::Backend>(t: &Tensor<B, 3>, b: usize, s: usize) -> Vec<f32> {
    t.clone()
        .slice([b..b + 1, s..s + 1, 0..8])
        .reshape([8])
        .into_data()
        .to_vec()
        .unwrap()
}

fn main() -> anyhow::Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let device = modernbert_rs::default_device();

    let model_id = "answerdotai/ModernBERT-base";
    let (config, model) = modernbert_rs::load_pretrained_masked_lm::<B>(model_id, &device)?;

    let input_ids_raw: Vec<i64> = vec![50281, 510, 5347, 273, 6181, 310, 50284, 15, 50282];
    let seq_len = input_ids_raw.len();

    let input_ids = Tensor::<B, 1, Int>::from_data(
        TensorData::new(input_ids_raw, [seq_len]),
        &device,
    )
    .unsqueeze::<2>();

    let attention_mask = Tensor::<B, 1, Bool>::from_data(
        TensorData::new(vec![true; seq_len], [seq_len]),
        &device,
    )
    .unsqueeze::<2>();

    println!("\n=== FULL VERIFICATION ===\n");

    // 1. Embedding
    let emb = model.bert.embedding.forward(input_ids.clone());
    compare(
        "Embedding [0,0,:8]",
        &slice8(&emb, 0, 0),
        &[-0.8092258, 0.06222587, 0.040681593, -0.10112307, -0.5578984, -0.30835769, -0.23023936, -0.20199698],
        1e-4,
    );

    // 2. Layer 0
    let h0 = model.bert.encoder.layers[0].forward(emb.clone(), attention_mask.clone());
    compare(
        "After layer 0 [0,0,:8]",
        &slice8(&h0, 0, 0),
        &[-0.9949685, 0.18551478, 0.43156168, -0.84268153, -1.4939029, 0.04717699, -0.58584487, 0.18063559],
        1e-3,
    );
    compare(
        "After layer 0 [0,6,:8] (mask)",
        &slice8(&h0, 0, 6),
        &[0.17429858, 0.00615973, 0.05057862, -0.00366864, -0.22418621, -0.00039529, 0.11519974, -0.02071383],
        1e-3,
    );

    // 3. Layer 1
    let h1 = model.bert.encoder.layers[1].forward(h0.clone(), attention_mask.clone());
    compare(
        "After layer 1 [0,0,:8]",
        &slice8(&h1, 0, 0),
        &[-0.78803569, 0.18392101, 0.59489930, -0.68515098, -1.57187057, -0.40377149, -0.55233985, 0.60727817],
        1e-3,
    );

    // 4. All layers
    let mut x = emb;
    for layer in &model.bert.encoder.layers {
        x = layer.forward(x, attention_mask.clone());
    }
    let final_h = model.bert.final_norm.forward(x);
    compare(
        "Final hidden [0,6,:8] (mask)",
        &slice8(&final_h, 0, 6),
        &[1.79634273, -0.11796506, -1.04253709, 0.75345469, 0.15632693, -0.32986072, 0.09934148, 0.07583860],
        1e-2,
    );

    // 5. MLM head
    let x = model.dense.forward(final_h);
    let x = burn::tensor::activation::gelu(x);
    let x = model.norm.forward(x);
    let logits = model.decoder.forward(x);

    let paris_score: f32 = logits
        .clone()
        .slice([0..1, 6..7, 7785..7786])
        .reshape([1])
        .into_data()
        .to_vec::<f32>()
        .unwrap()[0];

    compare(
        "Decoder output [0,6,:8]",
        &slice8(&logits, 0, 6),
        &[-8.430151, -3.8687239, 2.5789008, 4.0743794, 5.2323656, 0.7818805, 0.32556328, 2.1236706],
        0.5,
    );

    println!(
        "\n{:40} {} (Rust={:.2}, Python=22.13)",
        "Paris score",
        if (paris_score - 22.13).abs() < 1.0 { "PASS" } else { "FAIL" },
        paris_score
    );

    // Top-5 predictions
    let vocab_size = config.vocab_size;
    let mask_logits: Vec<f32> = logits
        .slice([0..1, 6..7, 0..vocab_size])
        .reshape([vocab_size])
        .into_data()
        .to_vec()
        .unwrap();
    let mut indexed: Vec<(usize, f32)> = mask_logits.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    println!("\nTop-5 predictions:");
    for (rank, (id, score)) in indexed.iter().take(5).enumerate() {
        println!("  {}: token_id={} score={:.4}", rank + 1, id, score);
    }
    println!("\nExpected: 7785 (Paris) = 22.13");

    Ok(())
}
