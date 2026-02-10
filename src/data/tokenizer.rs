use std::path::Path;
use std::sync::Arc;

pub trait Tokenizer: Send + Sync {
    fn encode(&self, text: &str, max_len: usize) -> Encoded;
    fn decode(&self, ids: &[u32]) -> String;
    fn vocab_size(&self) -> usize;
    fn pad_id(&self) -> u32;
    fn cls_id(&self) -> u32;
    fn sep_id(&self) -> u32;
    fn mask_id(&self) -> u32;
}

#[derive(Debug, Clone)]
pub struct Encoded {
    pub input_ids: Vec<u32>,
    pub attention_mask: Vec<u32>,
}

pub struct HfTokenizer {
    inner: tokenizers::Tokenizer,
    pad_token_id: u32,
    cls_token_id: u32,
    sep_token_id: u32,
    mask_token_id: u32,
}

impl HfTokenizer {
    pub fn from_pretrained(model_name: &str) -> anyhow::Result<Self> {
        log::info!("Loading tokeniser from HuggingFace: {}", model_name);
        let inner = tokenizers::Tokenizer::from_pretrained(model_name, None)
            .map_err(|e| anyhow::anyhow!("Failed to load tokeniser: {}", e))?;

        let get_id = |tok: &str| -> u32 {
            inner
                .token_to_id(tok)
                .unwrap_or_else(|| panic!("Token '{}' not found in vocabulary", tok))
        };

        let pad_token_id = inner.token_to_id("[PAD]").unwrap_or(0);
        let cls_token_id = inner
            .token_to_id("[CLS]")
            .or_else(|| inner.token_to_id("<s>"))
            .unwrap_or(1);
        let sep_token_id = inner
            .token_to_id("[SEP]")
            .or_else(|| inner.token_to_id("</s>"))
            .unwrap_or(2);
        let mask_token_id = inner
            .token_to_id("[MASK]")
            .or_else(|| inner.token_to_id("<mask>"))
            .unwrap_or(get_id("[UNK]"));

        log::info!(
            "Tokeniser loaded: vocab_size={}, pad={}, cls={}, sep={}, mask={}",
            inner.get_vocab_size(true),
            pad_token_id,
            cls_token_id,
            sep_token_id,
            mask_token_id
        );

        Ok(Self {
            inner,
            pad_token_id,
            cls_token_id,
            sep_token_id,
            mask_token_id,
        })
    }

    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        log::info!("Loading tokeniser from file: {}", path.as_ref().display());
        let inner = tokenizers::Tokenizer::from_file(path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokeniser: {}", e))?;

        let pad_token_id = inner.token_to_id("[PAD]").unwrap_or(0);
        let cls_token_id = inner
            .token_to_id("[CLS]")
            .or_else(|| inner.token_to_id("<s>"))
            .unwrap_or(1);
        let sep_token_id = inner
            .token_to_id("[SEP]")
            .or_else(|| inner.token_to_id("</s>"))
            .unwrap_or(2);
        let mask_token_id = inner
            .token_to_id("[MASK]")
            .or_else(|| inner.token_to_id("<mask>"))
            .unwrap_or(0);

        Ok(Self {
            inner,
            pad_token_id,
            cls_token_id,
            sep_token_id,
            mask_token_id,
        })
    }
}

impl Tokenizer for HfTokenizer {
    fn encode(&self, text: &str, max_len: usize) -> Encoded {
        let encoding = self.inner.encode(text, true).expect("Tokenisation failed");

        let mut input_ids: Vec<u32> = encoding.get_ids().to_vec();
        input_ids.truncate(max_len);

        let len = input_ids.len();
        let mut attention_mask = vec![1u32; len];

        while input_ids.len() < max_len {
            input_ids.push(self.pad_token_id);
            attention_mask.push(0);
        }

        Encoded {
            input_ids,
            attention_mask,
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        self.inner.decode(ids, true).unwrap_or_default()
    }

    fn vocab_size(&self) -> usize {
        self.inner.get_vocab_size(true)
    }

    fn pad_id(&self) -> u32 {
        self.pad_token_id
    }

    fn cls_id(&self) -> u32 {
        self.cls_token_id
    }

    fn sep_id(&self) -> u32 {
        self.sep_token_id
    }

    fn mask_id(&self) -> u32 {
        self.mask_token_id
    }
}

pub struct SimpleTokenizer {
    token_to_id: std::collections::HashMap<String, u32>,
    id_to_token: Vec<String>,
    pad_token_id: u32,
    cls_token_id: u32,
    sep_token_id: u32,
    mask_token_id: u32,
    unk_token_id: u32,
}

impl SimpleTokenizer {
    pub fn dummy(vocab_size: usize) -> Self {
        let mut token_to_id = std::collections::HashMap::new();
        let mut id_to_token = Vec::with_capacity(vocab_size);

        let special = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"];
        for (i, tok) in special.iter().enumerate() {
            token_to_id.insert(tok.to_string(), i as u32);
            id_to_token.push(tok.to_string());
        }

        for i in special.len()..vocab_size {
            let tok = format!("token_{}", i);
            token_to_id.insert(tok.clone(), i as u32);
            id_to_token.push(tok);
        }

        Self {
            pad_token_id: 0,
            unk_token_id: 1,
            cls_token_id: 2,
            sep_token_id: 3,
            mask_token_id: 4,
            token_to_id,
            id_to_token,
        }
    }
}

impl Tokenizer for SimpleTokenizer {
    fn encode(&self, text: &str, max_len: usize) -> Encoded {
        let mut ids = vec![self.cls_token_id];

        for word in text.split_whitespace() {
            let id = self
                .token_to_id
                .get(word)
                .copied()
                .unwrap_or(self.unk_token_id);
            ids.push(id);
            if ids.len() >= max_len - 1 {
                break;
            }
        }
        ids.push(self.sep_token_id);

        let len = ids.len();
        let mut attention_mask = vec![1u32; len];

        while ids.len() < max_len {
            ids.push(self.pad_token_id);
            attention_mask.push(0);
        }

        Encoded {
            input_ids: ids,
            attention_mask,
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        ids.iter()
            .filter_map(|&id| self.id_to_token.get(id as usize))
            .cloned()
            .collect::<Vec<_>>()
            .join(" ")
    }

    fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    fn pad_id(&self) -> u32 {
        self.pad_token_id
    }

    fn cls_id(&self) -> u32 {
        self.cls_token_id
    }

    fn sep_id(&self) -> u32 {
        self.sep_token_id
    }

    fn mask_id(&self) -> u32 {
        self.mask_token_id
    }
}

pub fn create_tokenizer(
    model_name: Option<&str>,
    tokenizer_path: Option<&str>,
    vocab_size: usize,
) -> anyhow::Result<Arc<dyn Tokenizer>> {
    if let Some(path) = tokenizer_path {
        Ok(Arc::new(HfTokenizer::from_file(path)?))
    } else if let Some(name) = model_name {
        Ok(Arc::new(HfTokenizer::from_pretrained(name)?))
    } else {
        log::info!("No tokeniser specified, using dummy whitespace tokeniser");
        Ok(Arc::new(SimpleTokenizer::dummy(vocab_size)))
    }
}
