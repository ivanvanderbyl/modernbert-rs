use std::path::PathBuf;

use burn::module::{Module, Param};
use burn::prelude::*;
use safetensors::SafeTensors;

use crate::config::ModernBertConfig;
use crate::model::{ModernBertForMaskedLm, ModernBertModel};

fn download_model_files(model_id: &str) -> anyhow::Result<(PathBuf, PathBuf)> {
    let api = hf_hub::api::sync::Api::new()?;
    let repo = api.model(model_id.to_string());

    log::info!("Downloading config.json from '{}'...", model_id);
    let config_path = repo.get("config.json")?;

    log::info!("Downloading model.safetensors from '{}'...", model_id);
    let weights_path = repo.get("model.safetensors")?;

    Ok((config_path, weights_path))
}

fn parse_hf_config(path: &std::path::Path) -> anyhow::Result<ModernBertConfig> {
    let text = std::fs::read_to_string(path)?;
    let v: serde_json::Value = serde_json::from_str(&text)?;

    let get_usize = |key: &str, default: usize| -> usize {
        v.get(key)
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(default)
    };

    let get_f64 =
        |key: &str, default: f64| -> f64 { v.get(key).and_then(|v| v.as_f64()).unwrap_or(default) };

    let defaults = ModernBertConfig::base();

    let config = ModernBertConfig::new()
        .with_vocab_size(get_usize("vocab_size", defaults.vocab_size))
        .with_hidden_size(get_usize("hidden_size", defaults.hidden_size))
        .with_num_layers(get_usize("num_hidden_layers", defaults.num_layers))
        .with_num_heads(get_usize("num_attention_heads", defaults.num_heads))
        .with_intermediate_size(get_usize("intermediate_size", defaults.intermediate_size))
        .with_max_position_embeddings(get_usize(
            "max_position_embeddings",
            defaults.max_position_embeddings,
        ))
        .with_global_rope_theta(get_f64("global_rope_theta", defaults.global_rope_theta))
        .with_local_rope_theta(get_f64("local_rope_theta", defaults.local_rope_theta))
        .with_local_attention_window(get_usize(
            "local_attention",
            defaults.local_attention_window,
        ))
        .with_global_attn_every_n_layers(get_usize(
            "global_attn_every_n_layers",
            defaults.global_attn_every_n_layers,
        ))
        .with_norm_eps(get_f64(
            "layer_norm_eps",
            get_f64("norm_eps", defaults.norm_eps),
        ))
        .with_attention_dropout(get_f64("attention_dropout", defaults.attention_dropout))
        .with_embedding_dropout(get_f64("embedding_dropout", defaults.embedding_dropout))
        .with_mlp_dropout(get_f64("mlp_dropout", defaults.mlp_dropout))
        .with_pad_token_id(get_usize("pad_token_id", defaults.pad_token_id))
        .with_cls_token_id(get_usize("cls_token_id", defaults.cls_token_id))
        .with_sep_token_id(get_usize("sep_token_id", defaults.sep_token_id))
        .with_mask_token_id(get_usize("mask_token_id", defaults.mask_token_id));

    log::info!(
        "HF config: hidden={}, layers={}, heads={}, intermediate={}, vocab={}",
        config.hidden_size,
        config.num_layers,
        config.num_heads,
        config.intermediate_size,
        config.vocab_size
    );

    Ok(config)
}

fn load_tensor_f32(st: &SafeTensors, key: &str) -> anyhow::Result<Vec<f32>> {
    let view = st
        .tensor(key)
        .map_err(|e| anyhow::anyhow!("Missing tensor '{}': {}", key, e))?;

    let data = view.data();
    match view.dtype() {
        safetensors::Dtype::F32 => {
            let floats: Vec<f32> = data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::BF16 => {
            let floats: Vec<f32> = data
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    f32::from_bits((bits as u32) << 16)
                })
                .collect();
            Ok(floats)
        }
        safetensors::Dtype::F16 => {
            let floats: Vec<f32> = data
                .chunks_exact(2)
                .map(|c| {
                    let bits = u16::from_le_bytes([c[0], c[1]]);
                    half_to_f32(bits)
                })
                .collect();
            Ok(floats)
        }
        other => anyhow::bail!("Unsupported dtype {:?} for tensor '{}'", other, key),
    }
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x3FF) as u32;

    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign << 31);
        }
        let mut e = exp;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e = e.wrapping_sub(1);
        }
        f &= 0x3FF;
        let exp32 = 127 - 15 + 1u32.wrapping_add(e);
        return f32::from_bits((sign << 31) | (exp32 << 23) | (f << 13));
    }
    if exp == 31 {
        let exp32 = 0xFFu32;
        return f32::from_bits((sign << 31) | (exp32 << 23) | (frac << 13));
    }

    let exp32 = exp + (127 - 15);
    f32::from_bits((sign << 31) | (exp32 << 23) | (frac << 13))
}

fn load_1d<B: Backend>(
    st: &SafeTensors,
    key: &str,
    len: usize,
    device: &B::Device,
) -> anyhow::Result<Tensor<B, 1>> {
    let data = load_tensor_f32(st, key)?;
    anyhow::ensure!(
        data.len() == len,
        "Shape mismatch for '{}': expected {}, got {}",
        key,
        len,
        data.len()
    );
    Ok(Tensor::from_floats(data.as_slice(), device))
}

fn load_2d<B: Backend>(
    st: &SafeTensors,
    key: &str,
    rows: usize,
    cols: usize,
    device: &B::Device,
) -> anyhow::Result<Tensor<B, 2>> {
    let data = load_tensor_f32(st, key)?;
    anyhow::ensure!(
        data.len() == rows * cols,
        "Shape mismatch for '{}': expected {}x{}={}, got {}",
        key,
        rows,
        cols,
        rows * cols,
        data.len()
    );
    Ok(Tensor::from_data(
        TensorData::new(data, [rows, cols]),
        device,
    ))
}

fn load_2d_transposed<B: Backend>(
    st: &SafeTensors,
    key: &str,
    pt_rows: usize,
    pt_cols: usize,
    device: &B::Device,
) -> anyhow::Result<Tensor<B, 2>> {
    let t = load_2d::<B>(st, key, pt_rows, pt_cols, device)?;
    Ok(t.transpose())
}

fn try_load_1d<B: Backend>(
    st: &SafeTensors,
    key: &str,
    len: usize,
    device: &B::Device,
) -> Option<Tensor<B, 1>> {
    load_1d::<B>(st, key, len, device).ok()
}

pub fn load_pretrained_model<B: Backend>(
    model_id: &str,
    device: &B::Device,
) -> anyhow::Result<(ModernBertConfig, ModernBertModel<B>)> {
    let (config_path, weights_path) = download_model_files(model_id)?;
    let config = parse_hf_config(&config_path)?;

    let bytes = std::fs::read(&weights_path)?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| anyhow::anyhow!("Failed to deserialise safetensors: {}", e))?;

    log_available_keys(&st);

    let model = config.init_model::<B>(device);
    let mut record = model.into_record();

    let h = config.hidden_size;
    let v = config.vocab_size;
    let inter = config.intermediate_size;

    // --- Embeddings ---
    record.embedding.token_embedding.weight = Param::from_tensor(load_2d::<B>(
        &st,
        "model.embeddings.tok_embeddings.weight",
        v,
        h,
        device,
    )?);
    record.embedding.norm.gamma = Param::from_tensor(load_1d::<B>(
        &st,
        "model.embeddings.norm.weight",
        h,
        device,
    )?);
    if let Some(b) = try_load_1d::<B>(&st, "model.embeddings.norm.bias", h, device) {
        record.embedding.norm.beta = Some(Param::from_tensor(b));
    }

    // --- Encoder layers ---
    for i in 0..config.num_layers {
        let layer = &mut record.encoder.layers[i];
        let prefix = format!("model.layers.{}", i);

        if i > 0 {
            if let Ok(w) = load_1d::<B>(&st, &format!("{}.attn_norm.weight", prefix), h, device) {
                layer.attn_norm.gamma = Param::from_tensor(w);
            }
            if let Ok(b) = load_1d::<B>(&st, &format!("{}.attn_norm.bias", prefix), h, device) {
                layer.attn_norm.beta = Some(Param::from_tensor(b));
            }
        }

        layer.attn.wqkv.weight = Param::from_tensor(load_2d_transposed::<B>(
            &st,
            &format!("{}.attn.Wqkv.weight", prefix),
            3 * h,
            h,
            device,
        )?);

        layer.attn.out_proj.weight = Param::from_tensor(load_2d_transposed::<B>(
            &st,
            &format!("{}.attn.Wo.weight", prefix),
            h,
            h,
            device,
        )?);

        let ffn_norm_w = format!("{}.mlp_norm.weight", prefix);
        let ffn_norm_b = format!("{}.mlp_norm.bias", prefix);
        layer.ffn_norm.gamma = Param::from_tensor(load_1d::<B>(&st, &ffn_norm_w, h, device)?);
        if let Some(b) = try_load_1d::<B>(&st, &ffn_norm_b, h, device) {
            layer.ffn_norm.beta = Some(Param::from_tensor(b));
        }

        let wi_key = format!("{}.mlp.Wi.weight", prefix);
        layer.ffn.up_proj.weight =
            Param::from_tensor(load_2d_transposed::<B>(&st, &wi_key, inter * 2, h, device)?);

        let wo_mlp_key = format!("{}.mlp.Wo.weight", prefix);
        layer.ffn.down_proj.weight =
            Param::from_tensor(load_2d_transposed::<B>(&st, &wo_mlp_key, h, inter, device)?);
    }

    // --- Final norm ---
    record.final_norm.gamma =
        Param::from_tensor(load_1d::<B>(&st, "model.final_norm.weight", h, device)?);
    if let Some(b) = try_load_1d::<B>(&st, "model.final_norm.bias", h, device) {
        record.final_norm.beta = Some(Param::from_tensor(b));
    }

    let model = config.init_model::<B>(device);
    let model = model.load_record(record);

    log::info!("Loaded pretrained base model from '{}'", model_id);
    Ok((config, model))
}

pub fn load_pretrained_masked_lm<B: Backend>(
    model_id: &str,
    device: &B::Device,
) -> anyhow::Result<(ModernBertConfig, ModernBertForMaskedLm<B>)> {
    let (config_path, weights_path) = download_model_files(model_id)?;
    let config = parse_hf_config(&config_path)?;

    let bytes = std::fs::read(&weights_path)?;
    let st = SafeTensors::deserialize(&bytes)
        .map_err(|e| anyhow::anyhow!("Failed to deserialise safetensors: {}", e))?;

    log_available_keys(&st);

    let model = config.init_masked_lm::<B>(device);
    let mut record = model.into_record();

    let h = config.hidden_size;
    let v = config.vocab_size;
    let inter = config.intermediate_size;

    // --- Embeddings ---
    record.bert.embedding.token_embedding.weight = Param::from_tensor(load_2d::<B>(
        &st,
        "model.embeddings.tok_embeddings.weight",
        v,
        h,
        device,
    )?);
    record.bert.embedding.norm.gamma = Param::from_tensor(load_1d::<B>(
        &st,
        "model.embeddings.norm.weight",
        h,
        device,
    )?);
    if let Some(b) = try_load_1d::<B>(&st, "model.embeddings.norm.bias", h, device) {
        record.bert.embedding.norm.beta = Some(Param::from_tensor(b));
    }

    // --- Encoder layers ---
    for i in 0..config.num_layers {
        let layer = &mut record.bert.encoder.layers[i];
        let prefix = format!("model.layers.{}", i);

        if i > 0 {
            if let Ok(w) = load_1d::<B>(&st, &format!("{}.attn_norm.weight", prefix), h, device) {
                layer.attn_norm.gamma = Param::from_tensor(w);
            }
            if let Ok(b) = load_1d::<B>(&st, &format!("{}.attn_norm.bias", prefix), h, device) {
                layer.attn_norm.beta = Some(Param::from_tensor(b));
            }
        }

        layer.attn.wqkv.weight = Param::from_tensor(load_2d_transposed::<B>(
            &st,
            &format!("{}.attn.Wqkv.weight", prefix),
            3 * h,
            h,
            device,
        )?);

        layer.attn.out_proj.weight = Param::from_tensor(load_2d_transposed::<B>(
            &st,
            &format!("{}.attn.Wo.weight", prefix),
            h,
            h,
            device,
        )?);

        layer.ffn_norm.gamma = Param::from_tensor(load_1d::<B>(
            &st,
            &format!("{}.mlp_norm.weight", prefix),
            h,
            device,
        )?);
        if let Some(b) = try_load_1d::<B>(&st, &format!("{}.mlp_norm.bias", prefix), h, device) {
            layer.ffn_norm.beta = Some(Param::from_tensor(b));
        }

        layer.ffn.up_proj.weight = Param::from_tensor(load_2d_transposed::<B>(
            &st,
            &format!("{}.mlp.Wi.weight", prefix),
            inter * 2,
            h,
            device,
        )?);

        layer.ffn.down_proj.weight = Param::from_tensor(load_2d_transposed::<B>(
            &st,
            &format!("{}.mlp.Wo.weight", prefix),
            h,
            inter,
            device,
        )?);
    }

    // --- Final norm ---
    record.bert.final_norm.gamma =
        Param::from_tensor(load_1d::<B>(&st, "model.final_norm.weight", h, device)?);
    if let Some(b) = try_load_1d::<B>(&st, "model.final_norm.bias", h, device) {
        record.bert.final_norm.beta = Some(Param::from_tensor(b));
    }

    // --- MLM head ---
    record.dense.weight = Param::from_tensor(load_2d_transposed::<B>(
        &st,
        "head.dense.weight",
        h,
        h,
        device,
    )?);
    if let Some(b) = try_load_1d::<B>(&st, "head.dense.bias", h, device) {
        record.dense.bias = Some(Param::from_tensor(b));
    }

    record.norm.gamma = Param::from_tensor(load_1d::<B>(&st, "head.norm.weight", h, device)?);
    if let Some(b) = try_load_1d::<B>(&st, "head.norm.bias", h, device) {
        record.norm.beta = Some(Param::from_tensor(b));
    }

    // decoder: weight may be absent (tied to embeddings), bias should be present
    if let Ok(w) = load_2d_transposed::<B>(&st, "decoder.weight", v, h, device) {
        record.decoder.weight = Param::from_tensor(w);
    } else {
        log::info!("decoder.weight not found in safetensors, tying to embedding weights");
        let emb_w = load_2d::<B>(&st, "model.embeddings.tok_embeddings.weight", v, h, device)?;
        // Embedding is [vocab, hidden], Burn Linear expects [in, out] = [hidden, vocab]
        record.decoder.weight = Param::from_tensor(emb_w.transpose());
    }

    if let Some(b) = try_load_1d::<B>(&st, "decoder.bias", v, device) {
        record.decoder.bias = Some(Param::from_tensor(b));
    }

    let model = config.init_masked_lm::<B>(device);
    let model = model.load_record(record);

    log::info!("Loaded pretrained MLM model from '{}'", model_id);
    Ok((config, model))
}

fn log_available_keys(st: &SafeTensors) {
    let mut keys: Vec<&str> = st.names().iter().map(|s| s.as_str()).collect();
    keys.sort();
    log::debug!("SafeTensors contains {} tensors:", keys.len());
    for key in &keys {
        if let Ok(view) = st.tensor(key) {
            log::debug!("  {} {:?} {:?}", key, view.shape(), view.dtype());
        }
    }
}
