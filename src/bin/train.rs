use anyhow::Result;
use burn::optim::{AdamWConfig, GradientsParams, Optimizer};
use burn::prelude::*;
use burn::tensor::backend::AutodiffBackend;
use clap::Parser;

use modernbert_rs::config::ModernBertConfig;
use modernbert_rs::data::batcher::MlmBatcher;
use modernbert_rs::data::dataset::load_text_dataset;
use modernbert_rs::data::tokenizer::create_tokenizer;

#[derive(Parser, Debug)]
#[command(
    name = "train",
    about = "Train ModernBERT with masked language modelling"
)]
struct Args {
    #[arg(long, default_value = "config.json")]
    config: String,

    #[arg(
        long,
        help = "HuggingFace model ID to load pretrained weights for finetuning (e.g. 'answerdotai/ModernBERT-base')"
    )]
    pretrained: Option<String>,

    #[arg(long, help = "Path to a local text file (one sentence per line)")]
    data: Option<String>,

    #[arg(long, help = "HuggingFace dataset repo ID (e.g. 'wikitext')")]
    hf_dataset: Option<String>,

    #[arg(
        long,
        default_value = "train.txt",
        help = "File within the HF dataset repo"
    )]
    hf_file: String,

    #[arg(
        long,
        help = "HuggingFace model name for tokeniser (e.g. 'answerdotai/ModernBERT-base')"
    )]
    tokenizer_model: Option<String>,

    #[arg(long, help = "Path to a local tokenizer.json file")]
    tokenizer_path: Option<String>,

    #[arg(long, default_value = "output")]
    output_dir: String,

    #[arg(long, default_value_t = 10)]
    epochs: usize,

    #[arg(long, default_value_t = 4)]
    batch_size: usize,

    #[arg(long, default_value_t = 128)]
    max_seq_len: usize,

    #[arg(long, default_value_t = 1e-4)]
    learning_rate: f64,

    #[arg(
        long,
        default_value_t = 10,
        help = "Log loss every N steps (0 = end of epoch only)"
    )]
    log_interval: usize,
}

fn train<B: AutodiffBackend>(args: &Args, device: B::Device) -> Result<()> {
    let (config, mut model) = if let Some(ref model_id) = args.pretrained {
        log::info!(
            "Loading pretrained weights from '{}' for finetuning",
            model_id
        );
        modernbert_rs::load_pretrained_masked_lm::<B>(model_id, &device)?
    } else {
        let config = if std::path::Path::new(&args.config).exists() {
            ModernBertConfig::load(&args.config)?
        } else {
            log::info!("Config file not found, using base defaults");
            ModernBertConfig::base()
        };
        let model = config.init_masked_lm::<B>(&device);
        (config, model)
    };

    log::info!(
        "Model: {} layers, {} hidden, {} heads",
        config.num_layers,
        config.hidden_size,
        config.num_heads
    );

    let tokenizer_model = args
        .tokenizer_model
        .as_deref()
        .or(args.pretrained.as_deref());
    let tokenizer = create_tokenizer(
        tokenizer_model,
        args.tokenizer_path.as_deref(),
        config.vocab_size,
    )?;

    let batcher = MlmBatcher::new(tokenizer, args.max_seq_len, 0.15);

    let dataset = load_text_dataset(
        args.data.as_deref(),
        args.hf_dataset.as_deref(),
        Some(args.hf_file.as_str()),
    )?;
    log::info!("Training on {} samples", dataset.len());
    let mut optim = AdamWConfig::new().init::<B, _>();

    for epoch in 0..args.epochs {
        let mut num_steps = 0usize;

        for chunk in dataset.chunks(args.batch_size) {
            let batch_texts: Vec<String> = chunk.to_vec();
            let batch = batcher.batch::<B>(&batch_texts, &device);

            let (_logits, loss) =
                model.forward_mlm(batch.input_ids, batch.attention_mask, batch.labels.clone());

            let grads = loss.backward();
            let grads = GradientsParams::from_grads(grads, &model);
            model = optim.step(args.learning_rate, model, grads);

            num_steps += 1;

            if args.log_interval > 0 && num_steps.is_multiple_of(args.log_interval) {
                let probe_batch = batcher.batch::<B>(
                    &batch_texts[..batch_texts.len().min(args.batch_size)],
                    &device,
                );
                let (_logits, probe_loss) = model.forward_mlm(
                    probe_batch.input_ids,
                    probe_batch.attention_mask,
                    probe_batch.labels.clone(),
                );
                let loss_val: f32 = probe_loss.into_data().to_vec::<f32>().unwrap()[0];
                log::info!(
                    "  Epoch {}/{} step {}: loss = {:.4}",
                    epoch + 1,
                    args.epochs,
                    num_steps,
                    loss_val
                );
            }
        }

        let probe_texts: Vec<String> = dataset
            .lines()
            .iter()
            .take(args.batch_size)
            .cloned()
            .collect();
        let probe_batch = batcher.batch::<B>(&probe_texts, &device);
        let (_logits, probe_loss) = model.forward_mlm(
            probe_batch.input_ids,
            probe_batch.attention_mask,
            probe_batch.labels.clone(),
        );
        let end_loss: f32 = probe_loss.into_data().to_vec::<f32>().unwrap()[0];

        log::info!(
            "Epoch {}/{}: end_loss = {:.4} ({} steps)",
            epoch + 1,
            args.epochs,
            end_loss,
            num_steps
        );
    }

    std::fs::create_dir_all(&args.output_dir)?;
    log::info!("Training complete. Output: {}", args.output_dir);

    Ok(())
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    let device = modernbert_rs::default_device();
    train::<modernbert_rs::MyAutodiffBackend>(&args, device)
}
