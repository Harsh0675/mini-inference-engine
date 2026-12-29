import numpy as np
import pytest
import torch

from engine.generate import generate, sample


class FakeModel:
    """Returns logits that pick a scripted list of token ids, in order."""

    def __init__(self, script, max_tokens=8192):
        self.script = list(script)
        self.max_tokens = max_tokens

    def new_cache(self):
        return []

    def forward(self, ids, cache):
        logits = np.zeros(49152, dtype=np.float32)
        logits[self.script.pop(0)] = 1.0
        return logits


def test_greedy():
    assert sample(np.array([0.0, 5.0, 1.0]), 0, 0.9, np.random.default_rng(0)) == 1


def test_top_p_drops_unlikely():
    rng = np.random.default_rng(0)
    assert {sample(np.array([10.0, 0.0, 0.0]), 1.0, 0.9, rng) for _ in range(50)} == {0}


def test_temperature_varies_between_close_choices():
    rng = np.random.default_rng(0)
    assert {sample(np.array([1.0, 1.0]), 1.0, 0.9, rng) for _ in range(50)} == {0, 1}


def test_emoji_split_over_tokens(tokenizer):
    ids = tokenizer.encode("🚀")
    assert len(ids) > 1
    pieces = list(generate(FakeModel(ids + [tokenizer.eos_id]), tokenizer, [1], temperature=0))
    assert "".join(pieces) == "🚀"
    assert all("\ufffd" not in p for p in pieces)


def test_stops_at_max_new(tokenizer):
    model = FakeModel([tokenizer.encode("a")[0]] * 100)
    assert len(list(generate(model, tokenizer, [1], max_new=4, temperature=0))) == 4


def test_stops_at_context_limit(tokenizer):
    model = FakeModel([tokenizer.encode("a")[0]] * 100, max_tokens=8)
    assert len(list(generate(model, tokenizer, [1] * 5, temperature=0))) == 3


def test_prompt_too_long(tokenizer):
    with pytest.raises(ValueError, match="too long"):
        list(generate(FakeModel([], max_tokens=4), tokenizer, [1] * 4))


def test_greedy_matches_reference(model, tokenizer, ref_model):
    ids = tokenizer.encode(tokenizer.chat_prompt([{"role": "user", "content": "Name a colour."}]))
    with torch.no_grad():
        full = ref_model.generate(torch.tensor([ids]), max_new_tokens=20, do_sample=False)[0]
    want = [i for i in full[len(ids):].tolist() if i != tokenizer.eos_id]
    got = "".join(generate(model, tokenizer, ids, max_new=20, temperature=0))
    assert got == tokenizer.decode(want)


class SizeRecorder(FakeModel):
    def __init__(self, end_token):
        super().__init__([])
        self.end_token, self.sizes = end_token, []

    def forward(self, ids, cache):
        self.sizes.append(len(ids))
        self.script = [self.end_token]
        return super().forward(ids, cache)


def test_long_prompt_is_fed_in_chunks(tokenizer):
    model = SizeRecorder(tokenizer.eos_id)
    assert list(generate(model, tokenizer, [1] * 600, temperature=0)) == []
    assert model.sizes == [256, 256, 88]


def stop_reason(stream):
    while True:
        try:
            next(stream)
        except StopIteration as done:
            return done.value


@pytest.mark.parametrize("script_end, max_new, max_tokens, reason", [
    (False, 4, 8192, "length"),
    (False, 256, 8, "length"),
    (True, 256, 8192, "stop"),
])
def test_reports_why_it_stopped(tokenizer, script_end, max_new, max_tokens, reason):
    token = tokenizer.eos_id if script_end else tokenizer.encode("a")[0]
    model = FakeModel([token] * 20, max_tokens=max_tokens)
    stream = generate(model, tokenizer, [1] * 3, max_new=max_new, temperature=0)
    assert stop_reason(stream) == reason
