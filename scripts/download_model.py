"""Download SmolLM2-135M-Instruct into models/."""
import urllib.request
from pathlib import Path

NAME = "SmolLM2-135M-Instruct"
BASE = f"https://huggingface.co/HuggingFaceTB/{NAME}/resolve/main"
FILES = ["config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"]
DEST = Path(__file__).resolve().parent.parent / "models" / NAME


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = DEST / name
        if target.exists():
            print(f"{name}: already there")
            continue
        part = DEST / f"{name}.part"
        print(f"{name}: downloading")
        urllib.request.urlretrieve(f"{BASE}/{name}", part)
        part.replace(target)


if __name__ == "__main__":
    main()
