import numpy as np
import pytest

from engine.loader import load_config, load_weights
from engine.tokenizer import Tokenizer


def test_config(model_dir):
    c = load_config(model_dir)
    assert (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
            c["num_key_value_heads"], c["vocab_size"]) == (576, 30, 9, 3, 49152)


def test_weights(model_dir):
    w = load_weights(model_dir)
    assert w["model.embed_tokens.weight"].shape == (49152, 576)
    assert w["model.layers.0.self_attn.k_proj.weight"].shape == (192, 576)
    assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in w.values())


def test_weights_match_reference(model_dir):
    from safetensors.torch import load_file

    want = load_file(str(model_dir / "model.safetensors"))
    got = load_weights(model_dir)
    assert set(got) == set(want)
    for name, tensor in want.items():
        assert np.array_equal(got[name], tensor.float().numpy()), name


def test_missing_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        load_weights(tmp_path)


def test_truncated_file_is_named(tmp_path, model_dir):
    with open(model_dir / "model.safetensors", "rb") as f:
        (tmp_path / "model.safetensors").write_bytes(f.read(1_000_000))
    with pytest.raises(ValueError, match="model.safetensors"):
        load_weights(tmp_path)


@pytest.mark.parametrize("name", ["config.json", "tokenizer.json"])
@pytest.mark.parametrize("content", [b"", b'{"half": ', b"<html>", b"{}"])
def test_damaged_json_file_is_named(tmp_path, name, content):
    (tmp_path / name).write_bytes(content)
    load = load_config if name == "config.json" else Tokenizer
    with pytest.raises(ValueError, match=name):
        load(tmp_path)


def test_damaged_weights_header_is_named(tmp_path):
    (tmp_path / "model.safetensors").write_bytes((100).to_bytes(8, "little") + b"x" * 100)
    with pytest.raises(ValueError, match="model.safetensors"):
        load_weights(tmp_path)
