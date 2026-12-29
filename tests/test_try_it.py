import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "try_it", Path(__file__).resolve().parent.parent / "scripts" / "try_it.py")


def load():
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_asks_every_question_and_shows_answers(monkeypatch):
    try_it = load()
    asked = []

    class Tok:
        def chat_prompt(self, messages):
            asked.append(messages[0]["content"])
            return "x"

        def encode(self, text):
            return [0]

    monkeypatch.setattr(try_it, "generate", lambda *a, **k: iter(["an ", "answer"]))
    out = []
    try_it.ask_all(None, Tok(), out.append)
    text = "".join(out)
    assert asked == try_it.QUESTIONS
    assert text.count("an answer") == len(try_it.QUESTIONS)
    assert "tokens/s" in text
