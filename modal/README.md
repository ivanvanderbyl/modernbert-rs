# Modal Deployment for ModernBERT Training

Run multi-GPU training on Modal's cloud infrastructure.

## Prerequisites

1. Create a [Modal account](https://modal.com)
2. Install the CLI: `pip install modal`
3. Authenticate: `modal token set`

## Upload Source Code

Sync project files to a Modal volume:

```bash
modal volume put burn-bert-src ./src /src
modal volume put burn-bert-src ./Cargo.toml /Cargo.toml
modal volume put burn-bert-src ./Cargo.lock /Cargo.lock
```

Verify the upload:

```bash
modal run modal/upload_src.py
```

## Build

Compile the training binary on a GPU instance (required once, or after code changes):

```bash
modal run modal/train.py --action build
```

## Train

### Default (4× A100)

```bash
modal run modal/train.py --action train
```

### Custom Configuration

```bash
modal run modal/train.py \
  --action train \
  --epochs 20 \
  --batch-size 32 \
  --num-gpus 4 \
  --hf-dataset "username/dataset-name" \
  --tokenizer-model "answerdotai/ModernBERT-base"
```

## GPU Options

Edit `gpu=` in `train.py` to change hardware:

| Config    | GPUs | VRAM        | Use Case                |
| --------- | ---- | ----------- | ----------------------- |
| `A100:1`  | 1    | 40/80 GB    | Small-scale experiments |
| `A100:4`  | 4    | 160/320 GB  | Standard pretraining    |
| `A100:8`  | 8    | 320/640 GB  | Large-scale pretraining |
| `H100:1`  | 1    | 80 GB       | Fast single-GPU runs    |
| `H100:4`  | 4    | 320 GB      | High-throughput         |
| `H100:8`  | 8    | 640 GB      | Maximum performance     |

## Download Checkpoints

```bash
modal volume get burn-bert-output /checkpoints ./output/checkpoints
```

## Volumes

| Volume             | Mount Point              | Purpose             |
| ------------------ | ------------------------ | ------------------- |
| `burn-bert-src`    | `/src`                   | Source code          |
| `burn-bert-output` | `/output`                | Checkpoints/outputs  |
| `hf-cache`         | `/root/.cache/huggingface` | HuggingFace cache  |
