# Mini local inference engine

Runs SmolLM2-135M-Instruct on the processor, written in Python and NumPy.
No cloud service is used once the model is downloaded.

Project page with a replay of real runs: https://harsh0675.github.io/mini-inference-engine/

## Setup (PowerShell)

    python -m venv .venv
    .\.venv\Scripts\python -m pip install -r requirements.txt
    .\.venv\Scripts\python scripts\download_model.py

## The web page

`docs/` is the project page. It can also run the engine in the visitor's browser.
After changing anything in `engine/`, copy it there:

    .\.venv\Scripts\python scripts\sync_site.py

## Run

    .\.venv\Scripts\python -m engine

`/exit` quits and Ctrl+C stops an answer. An answer stops after 256 tokens.
Each new question rereads the whole conversation, so long chats start answering
more slowly. Restart the chat to clear it.

Measured on an Intel i5-6300U: about 10 to 18 tokens per second.
The model is very small, so answers are simple and often wrong.

## Try it

    .\.venv\Scripts\python scripts\try_it.py

Asks five fixed questions and prints each answer with its speed.

## Tests

    .\.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .\.venv\Scripts\python -m pip install -r requirements-dev.txt
    .\.venv\Scripts\python -m pytest

## How it fits together

| File | What it does |
|------|--------------|
| `engine/loader.py` | Reads the model's settings and weights |
| `engine/tokenizer.py` | Turns text into token numbers and back |
| `engine/model.py` | Runs the model's layers, with a key/value cache |
| `engine/generate.py` | Picks the next token and streams text |
| `engine/__main__.py` | The chat in the command line |
