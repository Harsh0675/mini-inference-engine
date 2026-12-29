"""Pick tokens one at a time and turn them into text."""
import codecs
from collections.abc import Generator

import numpy as np

# Feeding a long prompt in pieces keeps attention's memory use small.
PROMPT_CHUNK = 256


def sample(logits: np.ndarray, temperature: float, top_p: float,
           rng: np.random.Generator) -> int:
    """Temperature 0 takes the likeliest token; otherwise sample from the top_p share."""
    if temperature <= 0:
        return int(np.argmax(logits))
    scaled = logits.astype(np.float64) / temperature
    probs = np.exp(scaled - scaled.max())
    probs /= probs.sum()
    order = np.argsort(-probs)
    keep = int(np.searchsorted(np.cumsum(probs[order]), top_p)) + 1
    chosen = order[:keep]
    return int(rng.choice(chosen, p=probs[chosen] / probs[chosen].sum()))


def generate(model, tok, prompt_ids: list[int], max_new: int = 256, temperature: float = 0.7,
             top_p: float = 0.9, seed: int | None = None) -> Generator[str, None, str]:
    """Yield the answer piece by piece; a piece is empty while a character is incomplete.

    Returns "stop" if the model ended its answer, "length" if a limit cut it off.
    """
    if len(prompt_ids) >= model.max_tokens:
        raise ValueError(f"prompt is too long: {len(prompt_ids)} tokens, "
                         f"the limit is {model.max_tokens}")
    rng = np.random.default_rng(seed)
    cache = model.new_cache()
    text = codecs.getincrementaldecoder("utf-8")("replace")
    *earlier, ids = [prompt_ids[i:i + PROMPT_CHUNK]
                     for i in range(0, len(prompt_ids), PROMPT_CHUNK)]
    for chunk in earlier:
        model.forward(chunk, cache)
    reason = "length"
    for _ in range(min(max_new, model.max_tokens - len(prompt_ids))):
        token = sample(model.forward(ids, cache), temperature, top_p, rng)
        if token == tok.eos_id:
            reason = "stop"
            break
        yield text.decode(tok.token_bytes(token))
        ids = [token]
    rest = text.decode(b"", final=True)
    if rest:
        yield rest
    return reason
