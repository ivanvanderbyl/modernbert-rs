"""Modal deployment for ModernBERT training with GPU support."""
import modal
import subprocess
import sys

app = modal.App("burn-bert-train")

cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.11",
    )
    .apt_install(
        "curl", "build-essential", "pkg-config", "libssl-dev",
        "git", "ca-certificates",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y",
        "echo 'source $HOME/.cargo/env' >> $HOME/.bashrc",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:"
                "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "CUDA_HOME": "/usr/local/cuda",
    })
)

hf_cache = modal.Volume.from_name("hf-cache", create_if_missing=True)
output_vol = modal.Volume.from_name("burn-bert-output", create_if_missing=True)
src_vol = modal.Volume.from_name("burn-bert-src", create_if_missing=True)

VOLUMES = {
    "/root/.cache/huggingface": hf_cache,
    "/output": output_vol,
    "/src": src_vol,
}


@app.function(image=cuda_image, gpu="A100:1", timeout=3600 * 4, volumes=VOLUMES)
def build():
    """Build the training binary inside the container."""
    subprocess.run(
        ["cargo", "build", "--release", "--features", "cuda",
         "--bin", "train", "--bin", "eval", "--bin", "infer"],
        cwd="/src",
        check=True,
        stdout=sys.stdout,
        stderr=sys.stderr,
    )
    output_vol.commit()


@app.function(image=cuda_image, gpu="A100:1", timeout=3600 * 8, memory=65536, volumes=VOLUMES)
def train(
    epochs: int = 10,
    batch_size: int = 16,
    max_seq_len: int = 128,
    learning_rate: float = 1e-4,
    hf_dataset: str | None = None,
    hf_file: str = "train.txt",
    tokenizer_model: str | None = None,
    data_path: str | None = None,
    log_interval: int = 10,
):
    """Run training on GPU."""
    cmd = [
        "/src/target/release/train",
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--max-seq-len", str(max_seq_len),
        "--learning-rate", str(learning_rate),
        "--log-interval", str(log_interval),
        "--output-dir", "/output/checkpoints",
    ]

    if hf_dataset:
        cmd.extend(["--hf-dataset", hf_dataset])
        cmd.extend(["--hf-file", hf_file])

    if tokenizer_model:
        cmd.extend(["--tokenizer-model", tokenizer_model])

    if data_path:
        cmd.extend(["--data", data_path])

    print(f"Running: {' '.join(cmd)}")
    subprocess.run(
        cmd,
        check=True,
        stdout=sys.stdout,
        stderr=sys.stderr,
        env={**dict(__import__("os").environ), "RUST_LOG": "info"},
    )
    output_vol.commit()


@app.local_entrypoint()
def main(
    action: str = "train",
    epochs: int = 10,
    batch_size: int = 16,
    hf_dataset: str = "",
    tokenizer_model: str = "",
):
    """CLI entrypoint for Modal deployment."""
    if action == "build":
        build.remote()
    elif action == "train":
        train.remote(
            epochs=epochs,
            batch_size=batch_size,
            hf_dataset=hf_dataset or None,
            tokenizer_model=tokenizer_model or None,
        )
    else:
        print(f"Unknown action: {action}. Use 'build' or 'train'.")
