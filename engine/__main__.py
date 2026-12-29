"""Command-line chat: python -m engine"""
import sys
import time
from collections.abc import Callable
from pathlib import Path

from engine.generate import generate
from engine.model import Model
from engine.tokenizer import Tokenizer

MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "SmolLM2-135M-Instruct"


def run(model, tok, read: Callable[[], str], write: Callable[[str], None]) -> None:
    write("Type a question. /exit quits, Ctrl+C stops an answer.\n")
    history: list[dict] = []
    while True:
        write("\n> ")
        try:
            question = read().strip()
        except (EOFError, KeyboardInterrupt):
            break
        if question == "/exit":
            break
        if not question:
            continue
        messages = [*history, {"role": "user", "content": question}]
        answer, count, start = [], 0, time.perf_counter()
        reason = None

        def stream():
            nonlocal reason
            reason = yield from generate(model, tok, tok.encode(tok.chat_prompt(messages)))

        try:
            for piece in stream():
                write(piece)
                answer.append(piece)
                count += 1
        except KeyboardInterrupt:
            write("\n[stopped]\n")
            continue
        except ValueError as error:
            history = []
            write(f"{error}. The conversation so far was cleared; ask again.\n")
            continue
        speed = count / max(time.perf_counter() - start, 1e-9)
        if reason == "length":
            write("\n[answer cut off at the length limit]")
        write(f"\n[{count} tokens, {speed:.1f} tokens/s]\n")
        history = [*messages, {"role": "assistant", "content": "".join(answer)}]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")

    def write(text: str) -> None:
        print(text, end="", flush=True)

    write("Loading the model...\n")
    try:
        model, tok = Model(MODEL_DIR), Tokenizer(MODEL_DIR)
    except (FileNotFoundError, ValueError) as error:
        sys.exit(f"{error}\nRun: python scripts/download_model.py")
    run(model, tok, input, write)


if __name__ == "__main__":
    main()
