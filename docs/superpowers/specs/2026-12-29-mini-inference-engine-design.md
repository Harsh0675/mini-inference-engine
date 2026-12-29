# Mini local inference engine: design

Status: approved in chat, 2026-12-29.

## Intent
A program of our own that loads a small language model and answers prompts on this PC, with no cloud service at run time. The assumed reason (not yet confirmed by the user) is to learn how inference engines such as basalt work.

## Goals
- Run one command, type a question, see the answer appear token by token, with tokens per second shown.
- Every step is readable Python that we wrote: model file loading, tokenizing, model layers, key/value cache, sampling.
- Output is checked against an established library on the same prompts.

## Non-goals (for now)
GPU support, web page, API server, large models, quantization, C++ speed-ups.

## Anti-goals
- A wrapper around an existing engine or a library's generate call. That would run but teach nothing.
- Unchecked output that only looks plausible.

## Constraints
- Intel i5-6300U (AVX2), 16 GB RAM, Intel HD Graphics 520, Windows 10.
- Python, compilers and CMake were not found on PATH.
- Ask before installing or downloading anything.

## Approaches
1. **Python with NumPy, from scratch (chosen).** Readable and quick to check. Slower than compiled code.
2. **C++ from the start.** Faster, but needs a compiler setup and hides the ideas behind more code.
3. **Use llama.cpp.** Best for daily use, but it is not building an engine.

## Decisions
- Model: HuggingFaceTB/SmolLM2-135M-Instruct (about 270 MB). Its answers will be simple and often wrong.
- Language: Python. The slowest maths may move to C++ later, as separate work.
- Reference for checking: Hugging Face `transformers` on CPU, used only in tests.

## Left to the builder
File layout, function boundaries, command-line options, sampling defaults.
