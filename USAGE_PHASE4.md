# Dataset Generator — Phase 4: RLHF (Preference Dataset)

Generate reinforcement learning from human feedback (RLHF) datasets where each sample
contains a prompt paired with a chosen (preferred) and rejected (less preferred) response.
Used for training reward models and applying PPO/DPO fine-tuning.

---

## Output Format

Each line is a JSON object with three fields:

```jsonl
{"prompt": "What is the best way to learn a new programming language?", "chosen": "Start with small projects that interest you. Build something real — a script, a tool, a game. Reading documentation helps but writing code is what builds intuition. Pick one resource and go deep rather than jumping between tutorials.", "rejected": "You should read books and watch videos about the language to learn it well."}
{"prompt": "Explain recursion in simple terms.", "chosen": "Recursion is when a function calls itself to solve a smaller version of the same problem. Think of it like Russian nesting dolls — each doll contains a smaller version of itself until you reach the smallest one, which has no more dolls inside.", "rejected": "Recursion means a function that calls itself repeatedly until a base case is reached."}
```

---

## Quickstart

```bash
uv run python main.py rlhf \
  --name "helpfulness" \
  --topic "general knowledge and reasoning" \
  --total 200 \
  --output data/rlhf.jsonl
```

---

## All Options

| Option | Default | Description |
|--------|---------|-------------|
| `--name` | *(required)* | Task name |
| `--topic` | *(required)* | Domain or topic for prompt generation |
| `--total` | *(required)* | Number of preference pairs to generate |
| `--description` | `""` | Extra context sent to the model |
| `--batch-size` | `3` | Prompts generated per pipeline round |
| `--workers` | `2` | Parallel pipeline rounds per loop iteration |
| `--min-response-len` | `50` | Minimum response length in characters |
| `--max-response-len` | `400` | Maximum response length in characters |
| `--output` | `output.jsonl` | Output file path |
| `--model` | `mistral` | Ollama model (used for generation and judging) |
| `--ollama-url` | `http://localhost:11434` | Ollama server URL |
| `--semantic-dedup` | off | Enable semantic deduplication on prompts |
| `--similarity-threshold` | `0.85` | Cosine similarity threshold (0–1) |
| `--embedding-model` | `all-MiniLM-L6-v2` | Embedding model for semantic dedup |

---

## How the Pipeline Works

RLHF generation is a multi-step process. Unlike the other dataset types (which make one
LLM call per batch), each RLHF round makes **four LLM calls** per worker:

```
Step 1 — Generate prompts
  One call produces N open-ended prompts on the topic.

Step 2 — Generate two responses per prompt (parallel)
  Two independent calls run simultaneously, each producing
  one response for every prompt. Same model, different outputs.

Step 3 — Judge
  One call receives all (prompt, A, B) triples and returns
  "A" or "B" for each — selecting the better response as chosen.

Step 4 — Validate + dedup + store
  Structural validation, length checks, hash dedup, optional
  semantic dedup. Valid pairs are written to the output file.
```

This means generating 100 preference pairs requires approximately **400+ LLM calls**.
Plan your batch size and workers accordingly.

---

## Examples

**General helpfulness**
```bash
uv run python main.py rlhf \
  --name "helpfulness" \
  --topic "everyday questions and practical advice" \
  --total 500 \
  --semantic-dedup \
  --output data/helpfulness_rlhf.jsonl
```

**Coding assistant**
```bash
uv run python main.py rlhf \
  --name "coding-rlhf" \
  --topic "Python programming questions and debugging" \
  --total 300 \
  --description "Questions a Python developer might ask" \
  --min-response-len 80 \
  --max-response-len 500 \
  --semantic-dedup \
  --output data/coding_rlhf.jsonl
```

**Customer support quality**
```bash
uv run python main.py rlhf \
  --name "support-quality" \
  --topic "e-commerce customer support scenarios" \
  --total 200 \
  --description "Polite, empathetic responses preferred over robotic ones" \
  --max-response-len 300 \
  --output data/support_rlhf.jsonl
```

---

## How Validation Works

Each candidate sample must pass before being saved:

1. **Structure** — must have `prompt`, `chosen`, and `rejected` as non-empty strings
2. **Distinctness** — `chosen` and `rejected` must not be identical
3. **Length** — both `chosen` and `rejected` must fall within `min/max-response-len`

Samples that fail any check are discarded silently.

---

## How Deduplication Works

Deduplication runs on the `prompt` field. If two rounds produce the same or very
similar prompt, only the first is kept.

- **Hash dedup** (always on): exact-match filter
- **Semantic dedup** (optional, strongly recommended): catches paraphrased prompts
  so the dataset covers a genuinely wide range of scenarios

```bash
uv run python main.py rlhf ... --semantic-dedup
```

---

## Tuning Tips

- **`--batch-size 3–5`** is optimal. Larger batches push more prompts through one
  judge call, but long judge inputs degrade judgment quality.
- **`--workers 2`** is a safe default. Each worker runs the full 4-step pipeline
  in parallel. More workers means more concurrent Ollama calls — test your machine's
  capacity before going above 3.
- **Response length matters for quality.** Very short responses (< 80 chars) tend
  to produce pairs where chosen and rejected are barely distinguishable. Use
  `--min-response-len 80` or higher for cleaner preference signal.
- **The same model generates and judges.** This creates mild self-preference bias —
  the model tends to prefer responses that match its own generation style. For
  higher-quality judgments, use a larger or different model.
- **`--semantic-dedup` is strongly recommended.** Without it, the model often
  generates thematically identical prompts (e.g. multiple variants of "explain X")
  that inflate sample counts without adding real diversity.

---

## Resume Support

Re-run the exact same command to continue from where it left off. Existing prompts
are loaded into the dedup index on startup so no duplicate prompts are introduced.

---

## Cost Awareness

RLHF is the most expensive dataset type in this system. Each preference pair requires:
- 1 prompt generation call
- 2 response generation calls
- 1 judge call

A target of 500 samples with `--batch-size 3 --workers 2` will make roughly **700+
Ollama calls**. On a 24GB VRAM machine with Mistral (Q4), expect around 15–30 minutes
depending on response length.

---

## Roadmap

- [x] Phase 1 — Classification datasets
- [x] Phase 2 — Tool calling / MCP datasets
- [x] Phase 3 — Instruction-following / SFT datasets
- [x] Phase 4 — RLHF preference datasets
- [x] Phase 5.1 — Embedding-based semantic deduplication
- [ ] Phase 5.2 — Coverage tracker and curriculum generation
- [ ] Claude API backend
