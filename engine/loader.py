"""Read a model folder: config.json and model.safetensors."""
import json
from pathlib import Path

import numpy as np


def load_config(model_dir: Path) -> dict:
    return json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))


def _to_float32(raw: bytes, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        # bfloat16 is the top half of a float32, and NumPy has no type for it.
        bits = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
        return bits.view(np.float32)
    if dtype == "F32":
        return np.frombuffer(raw, dtype="<f4").astype(np.float32)
    raise ValueError(f"unsupported tensor type {dtype}")


def load_weights(model_dir: Path) -> dict[str, np.ndarray]:
    path = Path(model_dir) / "model.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"missing model file: {path}")
    damaged = f"{path} is damaged or only partly downloaded; delete it and download again"
    weights = {}
    with open(path, "rb") as f:
        size = path.stat().st_size
        header_len = int.from_bytes(f.read(8), "little")
        if size < 8 or header_len > size - 8:
            raise ValueError(damaged)
        header = json.loads(f.read(header_len))
        start = 8 + header_len
        for name, info in header.items():
            if name == "__metadata__":
                continue
            begin, end = info["data_offsets"]
            if start + end > size:
                raise ValueError(damaged)
            f.seek(start + begin)
            array = _to_float32(f.read(end - begin), info["dtype"])
            weights[name] = array.reshape(info["shape"])
    return weights
