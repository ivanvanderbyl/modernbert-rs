# Agents

Always write in locale en-AU.

## Commands

- **Check**: `cargo check --features ndarray`
- **Clippy**: `cargo clippy --all-targets --features ndarray -- -D warnings`
- **Build**: `cargo build --release --features ndarray`
- **Test**: `cargo test --features ndarray`
- **Format**: `cargo fmt`

## Project

ModernBERT implementation in Burn (Rust deep learning framework).

### Backend features

Use one of: `ndarray`, `wgpu`, `cuda`, `tch`

### Binaries

- `train` — MLM pretraining
- `eval` — MLM evaluation
- `infer` — Inference (MLM fill-mask or embedding extraction)
