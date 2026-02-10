"""Upload source code to Modal volume for building."""
import modal
import subprocess
import os

app = modal.App("burn-bert-upload")
src_vol = modal.Volume.from_name("burn-bert-src", create_if_missing=True)


@app.function(
    volumes={"/src": src_vol},
    timeout=300,
)
def upload():
    """Upload is handled by volume mount — this just verifies."""
    import os
    for root, dirs, files in os.walk("/src"):
        depth = root.replace("/src", "").count(os.sep)
        if depth > 2:
            continue
        indent = " " * depth
        print(f"{indent}{os.path.basename(root)}/")
        for f in files[:10]:
            print(f"{indent}  {f}")
    src_vol.commit()


@app.local_entrypoint()
def main():
    """Sync local source to Modal volume.

    Usage:
        # First, sync files using modal volume:
        modal volume put burn-bert-src . /
        # Then run this to verify:
        modal run modal/upload_src.py
    """
    print("To upload source code, run:")
    print("  modal volume put burn-bert-src ./src /src")
    print("  modal volume put burn-bert-src ./Cargo.toml /Cargo.toml")
    print("  modal volume put burn-bert-src ./Cargo.lock /Cargo.lock")
    print()
    print("Then build with:")
    print("  modal run modal/train.py --action build")
    print()
    print("Then train with:")
    print("  modal run modal/train.py --action train --num-gpus 4")
