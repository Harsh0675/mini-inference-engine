import numpy as np
import pytest
import torch

IDS = [1, 4093, 28, 260, 5432, 7, 99]


def reference_logits(ref_model, ids):
    with torch.no_grad():
        return ref_model(torch.tensor([ids])).logits[0, -1].numpy()


def test_logits_match_reference(model, ref_model):
    out = model.forward(IDS, model.new_cache())
    want = reference_logits(ref_model, IDS)
    assert out.shape == (49152,)
    assert np.abs(out - want).max() < 1e-2
    assert out.argmax() == want.argmax()


def test_cache_matches_full_run(model):
    full = model.forward(IDS, model.new_cache())
    cache = model.new_cache()
    model.forward(IDS[:4], cache)
    for i in IDS[4:]:
        step = model.forward([i], cache)
    assert np.abs(step - full).max() < 1e-3


def test_several_new_tokens_after_cache(model, ref_model):
    ids = [(i * 977 + 11) % 49152 for i in range(120)]
    cache = model.new_cache()
    model.forward(ids[:50], cache)
    out = model.forward(ids[50:], cache)
    assert np.abs(out - reference_logits(ref_model, ids)).max() < 1e-2


def test_refuses_more_than_context(model):
    with pytest.raises(ValueError, match="8192"):
        model.forward([1] * (model.max_tokens + 1), model.new_cache())
