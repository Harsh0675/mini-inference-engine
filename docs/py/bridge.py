"""What the web page calls: the engine, answering one question at a time."""
from engine.generate import generate
from engine.model import Model
from engine.tokenizer import Tokenizer


class _Primed:
    """A model whose cache already holds the instructions that start every chat."""

    def __init__(self, model, prefix_ids):
        self.model = model
        self.prefix_cache = model.new_cache()
        model.forward(prefix_ids, self.prefix_cache)
        self.max_tokens = model.max_tokens - len(prefix_ids)

    def new_cache(self):
        # forward() replaces cache entries and never edits them, so a shallow copy is safe.
        return list(self.prefix_cache)

    def forward(self, ids, cache):
        return self.model.forward(ids, cache)


class Chat:
    def __init__(self, model, tok, max_new: int = 80):
        self.tok, self.max_new, self.reason = tok, max_new, None
        # Everything before the question is the same every time, so run it only once:
        # in a browser each token of it costs a noticeable fraction of a second.
        empty = tok.chat_prompt([{"role": "user", "content": ""}])
        self.prefix = empty[:empty.index("<|im_start|>user")]
        self.model = _Primed(model, tok.encode(self.prefix))
        self._pieces = iter(())

    def ask(self, question: str) -> None:
        prompt = self.tok.chat_prompt([{"role": "user", "content": question}])
        self.reason = None
        self._pieces = self._answer(self.tok.encode(prompt[len(self.prefix):]))

    def _answer(self, ids):
        self.reason = yield from generate(self.model, self.tok, ids,
                                          max_new=self.max_new, temperature=0)

    def next_piece(self):
        """The next bit of text, or None when the answer is finished."""
        return next(self._pieces, None)


def load(folder: str) -> Chat:
    return Chat(Model(folder), Tokenizer(folder))
