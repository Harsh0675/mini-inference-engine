import pytest

import engine.__main__ as cli


class Tok:
    def chat_prompt(self, messages):
        return "".join(m["content"] for m in messages)

    def encode(self, text):
        return [0] * len(text)


def run_with(monkeypatch, inputs, stub):
    monkeypatch.setattr(cli, "generate", stub)
    lines = iter(inputs)
    out = []

    def read():
        try:
            return next(lines)
        except StopIteration:
            raise EOFError

    cli.run(None, Tok(), read, out.append)
    return "".join(out)


def test_blank_input_skips_model(monkeypatch):
    calls = []
    run_with(monkeypatch, ["", "   ", "/exit"], lambda *a, **k: calls.append(1) or iter([]))
    assert calls == []


def test_prints_answer_and_speed(monkeypatch):
    out = run_with(monkeypatch, ["hello"], lambda *a, **k: iter(["Hi"]))
    assert "Hi" in out and "tokens/s" in out


def test_history_is_sent_with_next_question(monkeypatch):
    lengths = []

    def stub(model, tok, ids, **k):
        lengths.append(len(ids))
        yield "yes"

    run_with(monkeypatch, ["ab", "cd"], stub)
    assert lengths == [2, len("ab" + "yes" + "cd")]


def test_too_long_prompt_message(monkeypatch):
    lengths = []

    def stub(model, tok, ids, **k):
        lengths.append(len(ids))
        if len(lengths) == 1:
            raise ValueError("prompt is too long")
        yield "ok"

    out = run_with(monkeypatch, ["abcdef", "gh"], stub)
    assert "too long" in out and "ok" in out
    assert lengths == [6, 2]


def test_ctrl_c_keeps_chat_open(monkeypatch):
    lengths = []

    def stub(model, tok, ids, **k):
        lengths.append(len(ids))
        if len(lengths) == 1:
            raise KeyboardInterrupt
        yield "second answer"

    out = run_with(monkeypatch, ["one", "two"], stub)
    assert "stopped" in out and "second answer" in out


@pytest.mark.parametrize("reason, noted", [("length", True), ("stop", False)])
def test_says_when_answer_is_cut_off(monkeypatch, reason, noted):
    def stub(*a, **k):
        yield "half a sen"
        return reason

    out = run_with(monkeypatch, ["hi"], stub)
    assert ("length limit" in out) is noted
