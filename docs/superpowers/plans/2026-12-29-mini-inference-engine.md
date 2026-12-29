# Mini Local Inference Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run `python -m engine`, type a question, and see SmolLM2-135M answer token by token on this PC's processor, with tokens per second shown.

**Architecture:** A small `engine` package: a weight loader, a tokenizer, a model forward pass with a key/value cache, a sampler and a command-line chat. Each part is checked against Hugging Face `transformers`, which is used only in tests.

**Tech Stack:** Python 3.12, NumPy, pytest; `torch` (CPU) and `transformers` for tests only.

**Spec:** `docs/superpowers/specs/2026-12-29-mini-inference-engine-design.md`

## Global Constraints
- Windows 10, Intel i5-6300U, 16 GB RAM, processor only.
- Model: `HuggingFaceTB/SmolLM2-135M-Instruct`, stored in `models/SmolLM2-135M-Instruct/`.
- Files under `engine/` import only the standard library and NumPy. No `torch`, `transformers` or `tokenizers` there.
- Ask the user before installing or downloading anything.
- Commands below are PowerShell, run from the project root.

## Review Focus
1. Emoji, Hindi or other non-English text: it tokenizes like the reference and prints without broken characters (Tasks 3 and 5).
2. Empty or blank input: the chat asks again and does not run the model (Task 6).
3. A prompt or answer longer than the context limit: a clear message or a clean stop, no crash (Tasks 5 and 6).
4. Missing or half-downloaded model files: an error naming the file (Task 2).
5. Ctrl+C while an answer is printing: the answer stops and the chat stays open (Task 6).

---

### Task 1: Setup

**Files:** Create `requirements.txt`, `requirements-dev.txt`, `.gitignore`, `scripts/download_model.py`, `engine/__init__.py`

**Produces:** `.venv\Scripts\python`, and `models/SmolLM2-135M-Instruct/` holding `config.json`, `model.safetensors`, `tokenizer.json`, `tokenizer_config.json`.

- [ ] **Step 1: Ask the user** to approve installing Python 3.12 (`winget install Python.Python.3.12`), the packages below, and the model (about 270 MB). State the actual download sizes, including `torch`. Stop if declined.
- [ ] **Step 2:** Install Python and create `.venv`. `requirements.txt`: `numpy`. `requirements-dev.txt`: `-r requirements.txt`, `pytest`, `transformers`, `torch` (from the CPU wheel index).
- [ ] **Step 3:** Write `scripts/download_model.py`: fetch the four files from `https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/<name>` with `urllib`, writing to `<name>.part` and renaming when complete. Run it.
- [ ] **Step 4:** Verify: `Get-ChildItem models\SmolLM2-135M-Instruct` lists four files and no `.part`.
- [ ] **Step 5:** `.gitignore` excludes `.venv/`, `models/`, `__pycache__/`. Run `git init`, commit `"set up project"`. If Git is missing, say so and skip commits.

### Task 2: Weight loader

**Files:** Create `engine/loader.py`, `tests/test_loader.py`

**Produces:**
- `load_config(model_dir: Path) -> dict`
- `load_weights(model_dir: Path) -> dict[str, np.ndarray]` (all `float32`)

- [ ] **Step 1: Write the failing tests**

```python
MODEL = Path("models/SmolLM2-135M-Instruct")

def test_config():
    c = load_config(MODEL)
    assert (c["hidden_size"], c["num_hidden_layers"], c["num_attention_heads"],
            c["num_key_value_heads"], c["vocab_size"]) == (576, 30, 9, 3, 49152)

def test_weights():
    w = load_weights(MODEL)
    assert w["model.embed_tokens.weight"].shape == (49152, 576)
    assert w["model.layers.0.self_attn.k_proj.weight"].shape == (192, 576)
    assert all(a.dtype == np.float32 and np.isfinite(a).all() for a in w.values())

def test_missing_file_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="model.safetensors"):
        load_weights(tmp_path)

def test_truncated_file_is_named(tmp_path):
    (tmp_path / "model.safetensors").write_bytes((MODEL / "model.safetensors").read_bytes()[:1000000])
    with pytest.raises(ValueError, match="model.safetensors"):
        load_weights(tmp_path)
```

- [ ] **Step 2:** `.venv\Scripts\python -m pytest tests\test_loader.py -v`, expected FAIL (import error).
- [ ] **Step 3:** Implement. Safetensors layout: 8-byte little-endian header length, JSON header (`name -> {dtype, shape, data_offsets}`, skip `__metadata__`), then raw data; offsets count from the end of the header. NumPy has no `bfloat16`: read as `uint16`, shift left 16 into `uint32`, view as `float32`.
- [ ] **Step 4:** Run the tests, expected PASS. If a config value differs, check `config.json` before changing the test.
- [ ] **Step 5:** Commit `"load model weights"`.

### Task 3: Tokenizer

**Files:** Create `engine/tokenizer.py`, `tests/test_tokenizer.py`

**Produces:** `class Tokenizer` with `__init__(self, model_dir: Path)`, `encode(self, text: str) -> list[int]`, `decode(self, ids: list[int]) -> str`, `chat_prompt(self, messages: list[dict]) -> str`, `eos_id: int`

- [ ] **Step 1: Write the failing tests** (`ref = AutoTokenizer.from_pretrained(MODEL)`, `tok = Tokenizer(MODEL)`)

```python
CASES = ["Hello, world!", "  two  spaces\n\nnew lines", "it's 1234567 rupees",
         "नमस्ते दुनिया", "emoji 🚀👍", "<|im_start|>user\nhi<|im_end|>\n", ""]

@pytest.mark.parametrize("text", CASES)
def test_matches_reference(text):
    assert tok.encode(text) == ref.encode(text, add_special_tokens=False)
    assert tok.decode(tok.encode(text)) == text

def test_chat_prompt():
    m = [{"role": "user", "content": "What is 2+2?"}]
    assert tok.chat_prompt(m) == ref.apply_chat_template(m, tokenize=False, add_generation_prompt=True)

def test_eos():
    assert tok.eos_id == ref.eos_token_id
```

- [ ] **Step 2:** Run, expected FAIL.
- [ ] **Step 3:** Implement byte-level BPE from `tokenizer.json`: split out added special tokens first, apply the file's pre-tokenizer rules (including any digit splitting), map bytes to the GPT-2 byte alphabet, merge by lowest merge rank. `re` has no `\p{L}`; build the classes with `str.isalpha` / `isnumeric`. Write the chat format in Python to match the template in `tokenizer_config.json`, including its default system message.
- [ ] **Step 4:** Run, expected PASS.
- [ ] **Step 5:** Commit `"add tokenizer"`.

### Task 4: Model forward pass

**Files:** Create `engine/model.py`, `tests/test_model.py`

**Consumes:** `load_config`, `load_weights`

**Produces:** `class Model` with `__init__(self, model_dir: Path)`, `new_cache(self) -> list`, `forward(self, ids: list[int], cache: list) -> np.ndarray` returning logits of shape `(vocab_size,)` for the last position and appending to `cache`; `max_tokens: int`

- [ ] **Step 1: Write the failing tests** (reference: `AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)`)

```python
IDS = [1, 4093, 28, 260, 5432, 7, 99]

def test_logits_match_reference():
    out = model.forward(IDS, model.new_cache())
    want = ref(torch.tensor([IDS])).logits[0, -1].numpy()
    assert np.abs(out - want).max() < 1e-2
    assert out.argmax() == want.argmax()

def test_cache_matches_full_run():
    full = model.forward(IDS, model.new_cache())
    cache = model.new_cache()
    model.forward(IDS[:4], cache)
    for i in IDS[4:]:
        step = model.forward([i], cache)
    assert np.abs(step - full).max() < 1e-3
```

- [ ] **Step 2:** Run, expected FAIL.
- [ ] **Step 3:** Implement the Llama-style pass: embedding; per layer RMSNorm, attention, residual, RMSNorm, MLP `down(silu(gate(x)) * up(x))`, residual; final RMSNorm; output through the transposed embedding (tied weights). No biases. RoPE uses the Hugging Face "rotate half" layout with `rope_theta` from config, not interleaved pairs. Repeat each key/value head 3 times. Attention is causal, including when several new tokens follow a non-empty cache.
- [ ] **Step 4:** Run, expected PASS. If it fails, compare hidden states layer by layer with `output_hidden_states=True`.
- [ ] **Step 5:** Commit `"add model forward pass"`.

### Task 5: Generation

**Files:** Create `engine/generate.py`, `tests/test_generate.py`

**Consumes:** `Model`, `Tokenizer`

**Produces:**
- `sample(logits: np.ndarray, temperature: float, top_p: float, rng: np.random.Generator) -> int`
- `generate(model, tok, prompt_ids: list[int], max_new: int = 256, temperature: float = 0.7, top_p: float = 0.9, seed: int | None = None) -> Iterator[str]` yielding one string per token (may be empty); raises `ValueError` if `len(prompt_ids) >= model.max_tokens`

- [ ] **Step 1: Write the failing tests** (`FakeModel` is a test stub whose `forward` returns logits picking a scripted list of ids)

```python
def test_greedy():
    assert sample(np.array([0.0, 5.0, 1.0]), 0, 0.9, np.random.default_rng(0)) == 1

def test_top_p_drops_unlikely():
    rng = np.random.default_rng(0)
    assert {sample(np.array([10.0, 0.0, 0.0]), 1.0, 0.9, rng) for _ in range(50)} == {0}

def test_emoji_split_over_tokens():
    ids = tok.encode("🚀")
    out = "".join(generate(FakeModel(ids + [tok.eos_id]), tok, [1], temperature=0))
    assert out == "🚀" and "\ufffd" not in out

def test_stops_at_context_limit():
    m = FakeModel([tok.encode("a")[0]] * 100, max_tokens=8)
    assert len(list(generate(m, tok, [1] * 5, temperature=0))) <= 3

def test_prompt_too_long():
    with pytest.raises(ValueError):
        list(generate(FakeModel([], max_tokens=4), tok, [1] * 4))

def test_greedy_matches_reference():
    ids = tok.encode(tok.chat_prompt([{"role": "user", "content": "Name a colour."}]))
    want = ref.generate(torch.tensor([ids]), max_new_tokens=20, do_sample=False)[0][len(ids):]
    got = "".join(generate(Model(MODEL), tok, ids, max_new=20, temperature=0))
    assert got == tok.decode([i for i in want.tolist() if i != tok.eos_id])
```

- [ ] **Step 2:** Run, expected FAIL.
- [ ] **Step 3:** Implement. Temperature 0 means argmax. Hold back text while the decoded bytes end in an incomplete UTF-8 character. Stop at `eos_id`, `max_new` or `max_tokens`.
- [ ] **Step 4:** Run, expected PASS.
- [ ] **Step 5:** Commit `"add generation"`.

### Task 6: Command-line chat

**Files:** Create `engine/__main__.py`, `tests/test_cli.py`, `README.md`

**Consumes:** `Model`, `Tokenizer`, `generate`

**Produces:** `run(model, tok, read: Callable[[], str], write: Callable[[str], None]) -> None`; `/exit` or end of input quits.

- [ ] **Step 1: Write the failing tests** (patch `engine.__main__.generate` with a stub)

```python
def test_blank_input_skips_model(): ...   # inputs ["", "   ", "/exit"] -> stub call count == 0
def test_prints_answer_and_speed(): ...   # stub yields "Hi"; output contains "Hi" and "tokens/s"
def test_too_long_prompt_message(): ...   # stub raises ValueError("too long"); output contains "too long", next input still read
def test_ctrl_c_keeps_chat_open(): ...    # stub raises KeyboardInterrupt on first call only; second question is answered
```

- [ ] **Step 2:** Run, expected FAIL.
- [ ] **Step 3:** Implement. Keep the conversation history; on a too-long prompt, drop the history and say so. Set stdout to UTF-8. Print each piece with `flush=True`, then tokens per second.
- [ ] **Step 4:** `.venv\Scripts\python -m pytest -v`, expected all PASS.
- [ ] **Step 5:** Run `.venv\Scripts\python -m engine`, ask two questions, and record the measured tokens per second in `README.md` with setup and run steps.
- [ ] **Step 6:** Commit `"add chat command"`.
