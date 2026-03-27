# Dataset Generator — Usage Guide

A modular, token-efficient dataset generator for training and fine-tuning LLMs.
Runs locally via Ollama (Claude API support coming soon).

---

## Requirements

- [uv](https://docs.astral.sh/uv/) — Python package manager
- [Ollama](https://ollama.com/) running locally with at least one model pulled

---

## Setup

```bash
# Install dependencies
uv sync

# Pull a model in Ollama (if you haven't already)
ollama pull mistral
```

---

## Generating a Classification Dataset

```bash
uv run python main.py \
  --name "sentiment" \
  --labels "positive,negative,neutral" \
  --total 500
```

This generates 500 labeled samples and saves them to `output.jsonl`.

---

## All Options

| Option | Default | Description |
|--------|---------|-------------|
| `--name` | *(required)* | Name for this task |
| `--labels` | *(required)* | Comma-separated label list |
| `--total` | *(required)* | Number of samples to generate |
| `--description` | `""` | Task context sent to the model |
| `--batch-size` | `10` | Samples requested per LLM call |
| `--workers` | `2` | Parallel LLM calls per round |
| `--output` | `output.jsonl` | Output file path |
| `--model` | `mistral` | Ollama model to use |
| `--ollama-url` | `http://localhost:11434` | Ollama server URL |

---

## Examples

**Sentiment analysis**
```bash
uv run python main.py \
  --name "sentiment" \
  --labels "positive,negative,neutral" \
  --total 1000 \
  --description "Product review sentiment classification" \
  --output data/sentiment.jsonl
```

**Intent detection**
```bash
uv run python main.py \
  --name "intent" \
  --labels "book_flight,check_weather,set_reminder,cancel_order" \
  --total 500 \
  --description "Customer support intent classification" \
  --batch-size 15 \
  --workers 3 \
  --output data/intent.jsonl
```

**Using a different model**
```bash
uv run python main.py \
  --name "toxicity" \
  --labels "toxic,non-toxic" \
  --total 200 \
  --model llama3 \
  --output data/toxicity.jsonl
```

---

## Output Format

Each line in the output file is a JSON object:

```jsonl
{"input": "This product is amazing, works perfectly!", "label": "positive"}
{"input": "Delivery took three weeks and item was damaged.", "label": "negative"}
{"input": "It arrived on time.", "label": "neutral"}
```

---

## Resume Support

If generation is interrupted, re-run the exact same command. The generator
reads the existing output file, loads all previous samples into the dedup index,
and continues from where it left off without creating duplicates.

---

## How It Works

```
CLI input (name, labels, total)
        │
        ▼
  Prompt Compiler
  Builds a minimal, token-efficient prompt for the batch size
        │
        ▼
  Ollama (parallel workers)
  N async calls run simultaneously per round
        │
        ▼
  Validator
  Rejects any sample with a missing/wrong label or empty input
        │
        ▼
  Deduplication
  SHA-256 hash of (input, label) — duplicates are silently dropped
        │
        ▼
  JSONL Storage
  Valid, unique samples are appended to the output file
        │
        ▼
  Loop until target count is reached
```

---

## Tuning for Performance

- **`--batch-size`** — larger batches mean fewer LLM calls but more tokens per call.
  Recommended range for Ollama: `5–15`.
- **`--workers`** — parallel calls. Start at `2–3` for a 24GB VRAM machine.
  Too many workers will saturate Ollama and slow things down.
- If you get a lot of "Round produced 0 valid samples" warnings, the model may be
  struggling with the prompt. Try reducing batch size or adding a `--description`.

---

## Project Structure

```
dataset_generator/
  main.py                  ← CLI entry point
  core/
    prompt_compiler.py     ← builds token-efficient prompts
    batch_generator.py     ← parses JSON from LLM responses
  tasks/
    classification.py      ← TaskSpec and sample dataclasses
  llm/
    base.py                ← abstract LLMClient interface
    ollama_client.py       ← Ollama implementation
    claude_client.py       ← Claude stub (coming soon)
  validation/
    classification.py      ← validates label and input fields
  dedup/
    hash_index.py          ← hash-based deduplication + resume
  storage/
    jsonl_writer.py        ← append-only JSONL writer
  orchestration/
    runner.py              ← async generation loop
```

---

## Roadmap

- [x] Phase 1 — Classification datasets
- [ ] Phase 2 — Tool calling / MCP datasets
- [ ] Phase 3 — Instruction-following / SFT datasets
- [ ] Phase 4 — RLHF preference datasets
- [ ] Embedding-based semantic deduplication (FAISS)
- [ ] Coverage tracker and curriculum generation
- [ ] Claude API backend
