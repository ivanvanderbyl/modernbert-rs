use anyhow::Result;
use burn::prelude::*;
use clap::Parser;

use modernbert_rs::config::ModernBertConfig;
use modernbert_rs::data::batcher::MlmBatcher;
use modernbert_rs::data::dataset::load_text_dataset;
use modernbert_rs::data::tokenizer::create_tokenizer;

#[derive(Parser, Debug)]
#[command(
    name = "eval",
    about = "Evaluate ModernBERT on masked language modelling"
)]
struct Args {
    #[arg(long, default_value = "config.json")]
    config: String,

    #[arg(
        long,
        help = "HuggingFace model ID to load pretrained weights (e.g. 'answerdotai/ModernBERT-base')"
    )]
    pretrained: Option<String>,

    #[arg(long, help = "Path to a local text file (one sentence per line)")]
    data: Option<String>,

    #[arg(long, help = "HuggingFace dataset repo ID")]
    hf_dataset: Option<String>,

    #[arg(
        long,
        default_value = "test.txt",
        help = "File within the HF dataset repo"
    )]
    hf_file: String,

    #[arg(long, help = "HuggingFace model name for tokeniser")]
    tokenizer_model: Option<String>,

    #[arg(long, help = "Path to a local tokenizer.json file")]
    tokenizer_path: Option<String>,

    #[arg(long, default_value_t = 4)]
    batch_size: usize,

    #[arg(long, default_value_t = 128)]
    max_seq_len: usize,
}

fn evaluate<B: Backend>(args: &Args, device: B::Device) -> Result<()> {
    let (config, model) = if let Some(ref model_id) = args.pretrained {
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
    log::info!("Evaluating on {} samples", dataset.len());

    let mut total_loss = 0.0;
    let mut num_batches = 0;

    for chunk in dataset.chunks(args.batch_size) {
        let batch_texts: Vec<String> = chunk.to_vec();
        let batch = batcher.batch::<B>(&batch_texts, &device);

        let (_logits, loss) =
            model.forward_mlm(batch.input_ids, batch.attention_mask, batch.labels);

        let loss_val: f32 = loss.into_data().to_vec::<f32>().unwrap()[0];
        total_loss += loss_val as f64;
        num_batches += 1;
    }

    let avg_loss = if num_batches > 0 {
        total_loss / num_batches as f64
    } else {
        0.0
    };
    let perplexity = avg_loss.exp();

    log::info!("Eval loss: {:.4}", avg_loss);
    log::info!("Perplexity: {:.4}", perplexity);

    Ok(())
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    let device = modernbert_rs::default_device();
    evaluate::<modernbert_rs::MyBackend>(&args, device)
}
