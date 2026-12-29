"""Ask the model a few fixed questions: python scripts/try_it.py"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from engine.__main__ import MODEL_DIR  # noqa: E402
from engine.generate import generate  # noqa: E402
from engine.model import Model  # noqa: E402
from engine.tokenizer import Tokenizer  # noqa: E402

QUESTIONS = [
    "Hello! Who are you?",
    "What is the capital of France?",
    "Name three fruits.",
    "What is 2 + 2?",
    "Write one sentence about the sea.",
]


def ask_all(model, tok, write) -> None:
    """Answer each question on its own, picking the likeliest token so runs repeat."""
    for question in QUESTIONS:
        write(f"\n> {question}\n")
        prompt = tok.encode(tok.chat_prompt([{"role": "user", "content": question}]))
        count, start = 0, time.perf_counter()
        for piece in generate(model, tok, prompt, max_new=60, temperature=0):
            write(piece)
            count += 1
        speed = count / max(time.perf_counter() - start, 1e-9)
        write(f"\n[{count} tokens, {speed:.1f} tokens/s]\n")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")

    def write(text: str) -> None:
        print(text, end="", flush=True)

    write("Loading the model...\n")
    ask_all(Model(MODEL_DIR), Tokenizer(MODEL_DIR), write)


if __name__ == "__main__":
    main()
