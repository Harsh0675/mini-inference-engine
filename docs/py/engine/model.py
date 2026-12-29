"""Llama-style forward pass in NumPy, with a key/value cache."""
from pathlib import Path

import numpy as np

from engine.loader import load_config, load_weights


def _rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.exp(-x))


def _rotate(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """Rotary position embedding, first half paired with second half."""
    half = x.shape[-1] // 2
    swapped = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + swapped * sin


class Model:
    def __init__(self, model_dir: Path):
        c = load_config(model_dir)
        self.w = load_weights(model_dir)
        self.layers = c["num_hidden_layers"]
        self.heads = c["num_attention_heads"]
        self.kv_heads = c["num_key_value_heads"]
        self.head_dim = c["hidden_size"] // self.heads
        self.eps = c["rms_norm_eps"]
        self.max_tokens = c["max_position_embeddings"]
        step = np.arange(0, self.head_dim, 2, dtype=np.float32) / self.head_dim
        self.inv_freq = 1.0 / (c["rope_theta"] ** step)

    def new_cache(self) -> list:
        return [None] * self.layers

    def _split_heads(self, x: np.ndarray, heads: int) -> np.ndarray:
        return x.reshape(len(x), heads, self.head_dim).transpose(1, 0, 2)

    def _attention(self, x, layer: int, cache: list, cos, sin) -> np.ndarray:
        p = f"model.layers.{layer}.self_attn."
        q = self._split_heads(x @ self.w[p + "q_proj.weight"].T, self.heads)
        k = self._split_heads(x @ self.w[p + "k_proj.weight"].T, self.kv_heads)
        v = self._split_heads(x @ self.w[p + "v_proj.weight"].T, self.kv_heads)
        q, k = _rotate(q, cos, sin), _rotate(k, cos, sin)
        if cache[layer] is not None:
            k = np.concatenate([cache[layer][0], k], axis=1)
            v = np.concatenate([cache[layer][1], v], axis=1)
        cache[layer] = (k, v)

        repeat = self.heads // self.kv_heads
        keys, values = np.repeat(k, repeat, axis=0), np.repeat(v, repeat, axis=0)
        scores = q @ keys.transpose(0, 2, 1) / np.sqrt(self.head_dim, dtype=np.float32)
        new, total = q.shape[1], keys.shape[1]
        # A token may look at itself and earlier tokens only.
        future = np.arange(total)[None, :] > np.arange(total - new, total)[:, None]
        scores = np.where(future, -np.inf, scores)
        scores = np.exp(scores - scores.max(axis=-1, keepdims=True))
        scores /= scores.sum(axis=-1, keepdims=True)
        out = (scores @ values).transpose(1, 0, 2).reshape(new, -1)
        return out @ self.w[p + "o_proj.weight"].T

    def _mlp(self, x: np.ndarray, layer: int) -> np.ndarray:
        p = f"model.layers.{layer}.mlp."
        gate = _silu(x @ self.w[p + "gate_proj.weight"].T)
        return (gate * (x @ self.w[p + "up_proj.weight"].T)) @ self.w[p + "down_proj.weight"].T

    def forward(self, ids: list[int], cache: list) -> np.ndarray:
        past = 0 if cache[0] is None else cache[0][0].shape[1]
        if past + len(ids) > self.max_tokens:
            raise ValueError(f"input is longer than the model's limit of {self.max_tokens} tokens")
        positions = np.arange(past, past + len(ids), dtype=np.float32)
        angles = np.outer(positions, self.inv_freq)
        angles = np.concatenate([angles, angles], axis=-1)
        cos, sin = np.cos(angles), np.sin(angles)

        embed = self.w["model.embed_tokens.weight"]
        x = embed[ids]
        for layer in range(self.layers):
            p = f"model.layers.{layer}."
            normed = _rms_norm(x, self.w[p + "input_layernorm.weight"], self.eps)
            x = x + self._attention(normed, layer, cache, cos, sin)
            normed = _rms_norm(x, self.w[p + "post_attention_layernorm.weight"], self.eps)
            x = x + self._mlp(normed, layer)
        last = _rms_norm(x[-1], self.w["model.norm.weight"], self.eps)
        return embed @ last  # output weights are the embedding table
