use std::time::Instant;

use anyhow::Result;
use burn::prelude::*;
use clap::Parser;

use modernbert_rs::config::ModernBertConfig;
use modernbert_rs::data::tokenizer::create_tokenizer;

#[derive(Parser, Debug)]
#[command(name = "infer", about = "Run ModernBERT inference")]
struct Args {
    #[arg(long, default_value = "config.json")]
    config: String,

    #[arg(long, default_value = "mlm")]
    task: String,

    #[arg(
        long,
        help = "HuggingFace model ID to load pretrained weights (e.g. 'answerdotai/ModernBERT-base')"
    )]
    pretrained: Option<String>,

    #[arg(long, help = "HuggingFace model name for tokeniser")]
    tokenizer_model: Option<String>,

    #[arg(long, help = "Path to a local tokenizer.json file")]
    tokenizer_path: Option<String>,

    #[arg(long, default_value_t = 128)]
    max_seq_len: usize,

    #[arg(long, default_value_t = 5)]
    top_k: usize,

    #[arg(long, help = "Log inference timings")]
    timings: bool,

    text: Vec<String>,
}

fn infer_mlm<B: Backend>(args: &Args, device: B::Device) -> Result<()> {
    let t_start = Instant::now();

    let (config, model) = if let Some(ref model_id) = args.pretrained {
        let (config, model) = modernbert_rs::load_pretrained_masked_lm::<B>(model_id, &device)?;
        (config, model)
    } else {
        let config = if std::path::Path::new(&args.config).exists() {
            ModernBertConfig::load(&args.config)?
        } else {
            ModernBertConfig::base()
        };
        let model = config.init_masked_lm::<B>(&device);
        (config, model)
    };

    let t_model = t_start.elapsed();
    if args.timings {
        log::info!("[timings] Model load: {:.2?}", t_model);
    }

    let t_tok_start = Instant::now();
    let tokenizer_model = args
        .tokenizer_model
        .as_deref()
        .or(args.pretrained.as_deref());
    let tokenizer = create_tokenizer(
        tokenizer_model,
        args.tokenizer_path.as_deref(),
        config.vocab_size,
    )?;
    let t_tok = t_tok_start.elapsed();
    if args.timings {
        log::info!("[timings] Tokeniser load: {:.2?}", t_tok);
    }

    let input_text = if args.text.is_empty() {
        "The capital of France is [MASK].".to_string()
    } else {
        args.text.join(" ")
    };

    log::info!("Input: {}", input_text);

    let t_encode_start = Instant::now();
    let encoded = tokenizer.encode(&input_text, args.max_seq_len);
    let mask_token_id = tokenizer.mask_id();
    let mask_positions: Vec<usize> = encoded
        .input_ids
        .iter()
        .enumerate()
        .filter(|(_, &id)| id == mask_token_id)
        .map(|(i, _)| i)
        .collect();

    let input_ids = Tensor::<B, 1, Int>::from_data(
        TensorData::new(
            encoded
                .input_ids
                .iter()
                .map(|&x| x as i64)
                .collect::<Vec<_>>(),
            [args.max_seq_len],
        ),
        &device,
    )
    .unsqueeze::<2>();

    let attention_mask = Tensor::<B, 1, Bool>::from_data(
        TensorData::new(
            encoded
                .attention_mask
                .iter()
                .map(|&m| m != 0)
                .collect::<Vec<_>>(),
            [args.max_seq_len],
        ),
        &device,
    )
    .unsqueeze::<2>();
    let t_encode = t_encode_start.elapsed();
    if args.timings {
        log::info!(
            "[timings] Tokenise + tensor prep: {:.2?} ({} tokens)",
            t_encode,
            args.max_seq_len
        );
    }

    let t_forward_start = Instant::now();
    let vocab_size = tokenizer.vocab_size();
    let logits = model.forward(input_ids, attention_mask);
    let t_forward = t_forward_start.elapsed();
    if args.timings {
        log::info!("[timings] Forward pass: {:.2?}", t_forward);
    }

    let t_decode_start = Instant::now();
    for &pos in &mask_positions {
        let token_logits = logits
            .clone()
            .slice([0..1, pos..pos + 1, 0..vocab_size])
            .reshape([vocab_size]);

        let logits_data: Vec<f32> = token_logits.into_data().to_vec().unwrap();
        let mut indexed: Vec<(usize, f32)> = logits_data.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

        log::info!("Position {} predictions:", pos);
        for (rank, (id, score)) in indexed.iter().take(args.top_k).enumerate() {
            let token = tokenizer.decode(&[*id as u32]);
            log::info!("  {}: '{}' (score: {:.4})", rank + 1, token, score);
        }
    }
    let t_decode = t_decode_start.elapsed();

    if args.timings {
        log::info!("[timings] Decode + rank: {:.2?}", t_decode);
        let t_total = t_start.elapsed();
        log::info!("[timings] Total: {:.2?}", t_total);
        log::info!(
            "[timings] Inference only (encode + forward + decode): {:.2?}",
            t_encode + t_forward + t_decode
        );
    }

    Ok(())
}

fn infer_embedding<B: Backend>(args: &Args, device: B::Device) -> Result<()> {
    let t_start = Instant::now();

    let (config, model) = if let Some(ref model_id) = args.pretrained {
        modernbert_rs::load_pretrained_model::<B>(model_id, &device)?
    } else {
        let config = if std::path::Path::new(&args.config).exists() {
            ModernBertConfig::load(&args.config)?
        } else {
            ModernBertConfig::base()
        };
        let model = config.init_model::<B>(&device);
        (config, model)
    };

    let t_model = t_start.elapsed();
    if args.timings {
        log::info!("[timings] Model load: {:.2?}", t_model);
    }

    let t_tok_start = Instant::now();
    let tokenizer_model = args
        .tokenizer_model
        .as_deref()
        .or(args.pretrained.as_deref());
    let tokenizer = create_tokenizer(
        tokenizer_model,
        args.tokenizer_path.as_deref(),
        config.vocab_size,
    )?;
    let t_tok = t_tok_start.elapsed();
    if args.timings {
        log::info!("[timings] Tokeniser load: {:.2?}", t_tok);
    }

    let input_text = if args.text.is_empty() {
        "hello world".to_string()
    } else {
        args.text.join(" ")
    };

    log::info!("Input: {}", input_text);

    let t_encode_start = Instant::now();
    let encoded = tokenizer.encode(&input_text, args.max_seq_len);

    let input_ids = Tensor::<B, 1, Int>::from_data(
        TensorData::new(
            encoded
                .input_ids
                .iter()
                .map(|&x| x as i64)
                .collect::<Vec<_>>(),
            [args.max_seq_len],
        ),
        &device,
    )
    .unsqueeze::<2>();

    let attention_mask = Tensor::<B, 1, Bool>::from_data(
        TensorData::new(
            encoded
                .attention_mask
                .iter()
                .map(|&m| m != 0)
                .collect::<Vec<_>>(),
            [args.max_seq_len],
        ),
        &device,
    )
    .unsqueeze::<2>();
    let t_encode = t_encode_start.elapsed();
    if args.timings {
        log::info!(
            "[timings] Tokenise + tensor prep: {:.2?} ({} tokens)",
            t_encode,
            args.max_seq_len
        );
    }

    let t_forward_start = Instant::now();
    let output = model.forward(input_ids, attention_mask);
    let t_forward = t_forward_start.elapsed();
    if args.timings {
        log::info!("[timings] Forward pass: {:.2?}", t_forward);
    }

    let [_, _seq_len, hidden_size] = output.hidden_states.dims();

    let cls_embedding = output
        .hidden_states
        .slice([0..1, 0..1, 0..hidden_size])
        .reshape([hidden_size]);

    let data: Vec<f32> = cls_embedding.into_data().to_vec().unwrap();
    log::info!("Embedding dim: {}", data.len());
    log::info!("First 8 values: {:?}", &data[..8.min(data.len())]);

    if args.timings {
        let t_total = t_start.elapsed();
        log::info!("[timings] Total: {:.2?}", t_total);
        log::info!(
            "[timings] Inference only (encode + forward): {:.2?}",
            t_encode + t_forward
        );
    }

    Ok(())
}

fn main() -> Result<()> {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info")).init();
    let args = Args::parse();
    let device = modernbert_rs::default_device();

    match args.task.as_str() {
        "mlm" => infer_mlm::<modernbert_rs::MyBackend>(&args, device),
        "embedding" => infer_embedding::<modernbert_rs::MyBackend>(&args, device),
        other => {
            anyhow::bail!("Unknown task: {}. Use 'mlm' or 'embedding'.", other);
        }
    }
}
