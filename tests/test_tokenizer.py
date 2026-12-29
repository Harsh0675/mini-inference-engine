import random

import pytest

from engine.tokenizer import Tokenizer

CASES = ["Hello, world!", "  two  spaces\n\nnew lines", "it's 1234567 rupees",
         "नमस्ते दुनिया", "emoji 🚀👍", "<|im_start|>user\nhi<|im_end|>\n", "",
         "tabs\t\tand trailing   ", "x² + Ⅻ = ½ ٣", "I'LL can't we've snake_case"]


@pytest.fixture(scope="module")
def tok(model_dir):
    return Tokenizer(model_dir)


@pytest.fixture(scope="module")
def file_tokenizer(model_dir):
    """The reference for token ids: tokenizer.json as written.

    AutoTokenizer (transformers 5.27) rebuilds this model's tokenizer and drops
    the file's digit splitting, so it is not used for ids.
    """
    from tokenizers import Tokenizer as FileTokenizer

    ref = FileTokenizer.from_file(str(model_dir / "tokenizer.json"))
    return lambda text: ref.encode(text, add_special_tokens=False).ids


@pytest.mark.parametrize("text", CASES)
def test_matches_reference(tok, file_tokenizer, text):
    assert tok.encode(text) == file_tokenizer(text)
    assert tok.decode(tok.encode(text)) == text


def test_random_text_matches_reference(tok, file_tokenizer):
    rng = random.Random(0)
    pool = list("abcXYZ019 .,!?'\"-_()\n\t\r") + ["é", "ß", "中", "ा", "्", "🚀", "\u00a0", "\u3000", "'s", "  "]
    for _ in range(500):
        text = "".join(rng.choice(pool) for _ in range(rng.randint(1, 30)))
        assert tok.encode(text) == file_tokenizer(text), repr(text)


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "What is 2+2?"}],
    [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
     {"role": "assistant", "content": "Hello"}, {"role": "user", "content": "Bye"}],
])
def test_chat_prompt(tok, ref_tokenizer, messages):
    want = ref_tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    assert tok.chat_prompt(messages) == want


def test_eos(tok, ref_tokenizer):
    assert tok.eos_id == ref_tokenizer.eos_token_id


def test_token_bytes_join_to_text(tok):
    ids = tok.encode("a 🚀 <|im_end|>")
    assert b"".join(tok.token_bytes(i) for i in ids).decode() == "a 🚀 <|im_end|>"


@pytest.mark.parametrize("text", ["hi \x04", "\x04\x06\x16", "a\U00040000b"])
def test_bytes_missing_from_vocabulary(tok, file_tokenizer, text):
    assert tok.encode(text) == file_tokenizer(text)
