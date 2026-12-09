"""Restore and verify ViST-MAE checkpoints after cloning the repository."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    args = parser.parse_args()
    bundle = Path(__file__).resolve().parent / "checkpoints"
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for checkpoint in manifest.values():
        destination = args.output_dir / checkpoint["file"]
        if destination.exists():
            if sha256(destination) != checkpoint["sha256"]:
                raise ValueError(f"Existing checkpoint has a different checksum: {destination}")
            print(destination)
            continue
        temporary = destination.with_suffix(".pt.tmp")
        with temporary.open("xb") as output:
            try:
                for part in checkpoint["parts"]:
                    with (bundle / part).open("rb") as source:
                        shutil.copyfileobj(source, output)
            except Exception:
                output.close()
                temporary.unlink()
                raise
        if sha256(temporary) != checkpoint["sha256"]:
            temporary.unlink()
            raise ValueError(f"Checkpoint checksum mismatch: {destination}")
        temporary.replace(destination)
        print(destination)


if __name__ == "__main__":
    main()
