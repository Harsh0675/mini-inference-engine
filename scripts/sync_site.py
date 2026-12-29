"""Copy the engine into docs/, where the web page can fetch it."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = ["__init__.py", "loader.py", "tokenizer.py", "model.py", "generate.py"]


def main() -> None:
    target = ROOT / "docs" / "py" / "engine"
    target.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(ROOT / "engine" / name, target / name)


if __name__ == "__main__":
    main()
