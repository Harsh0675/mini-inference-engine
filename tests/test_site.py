"""The Python that the web page runs."""
import importlib.util
from pathlib import Path

import pytest

from engine.generate import generate

ROOT = Path(__file__).resolve().parent.parent
SITE = ROOT / "docs" / "py"
FRANCE = "What is the capital of France?"


def load_bridge():
    spec = importlib.util.spec_from_file_location("bridge", SITE / "bridge.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", ["__init__.py", "loader.py", "tokenizer.py", "model.py", "generate.py"])
def test_site_engine_is_a_copy_of_the_source(name):
    source = (ROOT / "engine" / name).read_text(encoding="utf-8")
    assert (SITE / "engine" / name).read_text(encoding="utf-8") == source, "run scripts/sync_site.py"


@pytest.fixture(scope="module")
def chat(model, tokenizer):
    return load_bridge().Chat(model, tokenizer, max_new=12)


def answer(chat, question):
    chat.ask(question)
    pieces = []
    while (piece := chat.next_piece()) is not None:
        pieces.append(piece)
    return "".join(pieces)


def test_answer_matches_the_full_engine(chat, model, tokenizer):
    ids = tokenizer.encode(tokenizer.chat_prompt([{"role": "user", "content": FRANCE}]))
    want = "".join(generate(model, tokenizer, ids, max_new=12, temperature=0))
    assert answer(chat, FRANCE) == want


def test_questions_do_not_affect_each_other(chat):
    first = answer(chat, "Name a colour.")
    answer(chat, "What is 2 + 2?")
    assert answer(chat, "Name a colour.") == first


@pytest.mark.parametrize("question, reason", [(FRANCE, "stop"), ("Name three fruits.", "length")])
def test_reports_why_it_ended(chat, question, reason):
    answer(chat, question)
    assert chat.reason == reason


def test_instructions_are_run_once_not_per_question(model, tokenizer, monkeypatch):
    chat = load_bridge().Chat(model, tokenizer, max_new=2)
    sizes, forward = [], model.forward
    monkeypatch.setattr(model, "forward", lambda ids, cache: sizes.append(len(ids)) or forward(ids, cache))
    answer(chat, FRANCE)
    full = tokenizer.encode(tokenizer.chat_prompt([{"role": "user", "content": FRANCE}]))
    assert sizes[0] < len(full) - 15
