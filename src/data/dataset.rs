use std::io::BufRead;
use std::path::{Path, PathBuf};

pub struct TextDataset {
    lines: Vec<String>,
}

impl TextDataset {
    pub fn from_file(path: impl AsRef<Path>) -> anyhow::Result<Self> {
        let file = std::fs::File::open(path)?;
        let reader = std::io::BufReader::new(file);
        let lines: Vec<String> = reader
            .lines()
            .map_while(Result::ok)
            .filter(|l| !l.trim().is_empty())
            .collect();
        log::info!("Loaded {} lines from file", lines.len());
        Ok(Self { lines })
    }

    pub fn from_hf(repo_id: &str, filename: &str) -> anyhow::Result<Self> {
        let path = download_dataset_file(repo_id, filename)?;
        Self::from_file(path)
    }

    pub fn from_lines(lines: Vec<String>) -> Self {
        Self { lines }
    }

    pub fn lines(&self) -> &[String] {
        &self.lines
    }

    pub fn len(&self) -> usize {
        self.lines.len()
    }

    pub fn is_empty(&self) -> bool {
        self.lines.is_empty()
    }

    pub fn chunks(&self, size: usize) -> impl Iterator<Item = &[String]> {
        self.lines.chunks(size)
    }

    pub fn dummy() -> Self {
        Self {
            lines: vec![
                "the quick brown fox jumps over the lazy dog".to_string(),
                "a stitch in time saves nine".to_string(),
                "all that glitters is not gold".to_string(),
                "to be or not to be that is the question".to_string(),
                "the early bird catches the worm".to_string(),
                "actions speak louder than words".to_string(),
                "knowledge is power and ignorance is bliss".to_string(),
                "the pen is mightier than the sword".to_string(),
            ],
        }
    }
}

pub fn download_dataset_file(repo_id: &str, filename: &str) -> anyhow::Result<PathBuf> {
    log::info!(
        "Downloading dataset file '{}' from '{}'...",
        filename,
        repo_id
    );

    let api = hf_hub::api::sync::Api::new()?;
    let repo = api.dataset(repo_id.to_string());
    let path = repo.get(filename)?;

    log::info!("Dataset file cached at: {}", path.display());
    Ok(path)
}

pub fn download_dataset_files(repo_id: &str, filenames: &[&str]) -> anyhow::Result<Vec<PathBuf>> {
    let api = hf_hub::api::sync::Api::new()?;
    let repo = api.dataset(repo_id.to_string());

    let mut paths = Vec::with_capacity(filenames.len());
    for filename in filenames {
        log::info!("Downloading '{}' from '{}'...", filename, repo_id);
        let path = repo.get(filename)?;
        log::info!("  Cached at: {}", path.display());
        paths.push(path);
    }

    Ok(paths)
}

pub fn load_text_dataset(
    data_path: Option<&str>,
    hf_dataset: Option<&str>,
    hf_file: Option<&str>,
) -> anyhow::Result<TextDataset> {
    if let Some(path) = data_path {
        TextDataset::from_file(path)
    } else if let Some(repo) = hf_dataset {
        let filename = hf_file.unwrap_or("train.txt");
        TextDataset::from_hf(repo, filename)
    } else {
        log::info!("No dataset specified, using dummy data");
        Ok(TextDataset::dummy())
    }
}
