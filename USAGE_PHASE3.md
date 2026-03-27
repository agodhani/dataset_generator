# Dataset Generator — Phase 3: SFT (Instruction → Response)

Generate supervised fine-tuning datasets where each sample pairs a natural language
instruction with a direct, high-quality response. Used for training chat models,
assistants, and domain-specific responders.

---

## Output Format

Each line is a JSON object with two fields:

```jsonl
{"instruction": "Explain what a Python decorator is.", "response": "A decorator is a function that wraps another function to extend its behavior without modifying its source code. You apply it with @decorator_name above the function definition."}
{"instruction": "How do I handle a KeyError in Python?", "response": "Use a try/except block: try: value = d[key] except KeyError: value = default. Or use d.get(key, default) to return a fallback without raising."}
```

---

## Quickstart

```bash
uv run python main.py sft \
  --name "python-tutor" \
  --topic "Python programming" \
  --total 500 \
  --output data/python_sft.jsonl
```

---

## All Options

| Option | Default | Description |
|--------|---------|-------------|
| `--name` | *(required)* | Task name |
| `--topic` | *(required)* | Domain or topic for the dataset |
| `--total` | *(required)* | Number of samples to generate |
| `--description` | `""` | Extra context sent to the model |
| `--examples-file` | `""` | Path to a JSON file with up to 2 few-shot examples |
| `--min-response-len` | `50` | Minimum response length in characters |
| `--max-response-len` | `500` | Maximum response length in characters |
| `--batch-size` | `5` | Samples requested per LLM call |
| `--workers` | `2` | Parallel LLM calls per round |
| `--output` | `output.jsonl` | Output file path |
| `--model` | `mistral` | Ollama model name |
| `--ollama-url` | `http://localhost:11434` | Ollama server URL |
| `--semantic-dedup` | off | Enable semantic deduplication |
| `--similarity-threshold` | `0.85` | Cosine similarity threshold (0–1) |
| `--embedding-model` | `all-MiniLM-L6-v2` | Embedding model for semantic dedup |

---

## Few-Shot Examples

SFT generation benefits significantly from 1–2 seed examples that show the model
the expected style, length, and tone of responses. Without examples, models may
produce inconsistent formatting or length.

### Format: `examples.json`

```json
[
  {
    "instruction": "How do I reverse a list in Python?",
    "response": "Use slicing: my_list[::-1] returns a reversed copy. To reverse in-place, call my_list.reverse(). For example, [1, 2, 3][::-1] gives [3, 2, 1]."
  },
  {
    "instruction": "What is the difference between a list and a tuple?",
    "response": "Lists are mutable (you can add, remove, or change elements) while tuples are immutable. Use tuples for fixed data like coordinates or config values; use lists when the collection needs to change."
  }
]
```

### Using examples:

```bash
uv run python main.py sft \
  --name "python-tutor" \
  --topic "Python programming" \
  --total 500 \
  --examples-file examples.json \
  --output data/python_sft.jsonl
```

Only the first 2 examples in the file are used — keeping token cost per call fixed.

---

## Examples

**Python programming assistant**
```bash
uv run python main.py sft \
  --name "python-tutor" \
  --topic "Python programming" \
  --total 1000 \
  --examples-file examples/python.json \
  --min-response-len 80 \
  --max-response-len 400 \
  --semantic-dedup \
  --output data/python_sft.jsonl
```

**Customer support responses**
```bash
uv run python main.py sft \
  --name "support-sft" \
  --topic "e-commerce customer support" \
  --total 500 \
  --description "Polite, concise responses for an online retail platform" \
  --examples-file examples/support.json \
  --max-response-len 300 \
  --output data/support_sft.jsonl
```

**Medical Q&A (short factual responses)**
```bash
uv run python main.py sft \
  --name "medical-qa" \
  --topic "general health and wellness questions" \
  --total 800 \
  --description "Factual, non-diagnostic responses appropriate for a general audience" \
  --min-response-len 30 \
  --max-response-len 200 \
  --semantic-dedup \
  --output data/medical_qa.jsonl
```

---

## How Validation Works

Each sample must pass three checks before being saved:

1. **Structure** — must have both `instruction` and `response` fields as non-empty strings
2. **Minimum length** — `response` must be at least `--min-response-len` characters
3. **Maximum length** — `response` must not exceed `--max-response-len` characters

Samples that fail are discarded. The generator continues until the target count of
valid samples is reached.

---

## How Deduplication Works

Deduplication runs on the `instruction` field.

- **Hash dedup** (always on): exact-match filter — catches character-identical instructions
- **Semantic dedup** (optional): catches paraphrase instructions like
  *"How do I reverse a list?"* vs *"What's the best way to reverse a list in Python?"*

For SFT datasets, semantic dedup is strongly recommended. Paraphrased instructions
are common and will silently inflate your sample count without adding diversity.

```bash
uv run python main.py sft ... --semantic-dedup
```

See `USAGE_PHASE5_EMBEDDING_DEDUP.md` for full configuration options.

---

## How the Prompt Works

The generator sends a minimal, token-efficient prompt per batch. No outputs from
previous batches are included — keeping token cost flat across the entire run.

```
TASK: instruction_following
TOPIC: Python programming
CONTEXT: Beginner-friendly Python tutorials
COUNT: 5
MAX_RESPONSE_TOKENS: 125

EXAMPLES:
Instruction: How do I reverse a list in Python?
Response: Use slicing: my_list[::-1] returns a reversed copy...

CONSTRAINTS:
- instruction must be clear and specific
- response must directly and completely address the instruction
- vary instruction styles: questions, commands, requests

OUTPUT: JSON array only — no extra text.
Example: [{"instruction": "...", "response": "..."}]
```

`MAX_RESPONSE_TOKENS` is derived from `--max-response-len ÷ 4` and acts as a hint
to the model — the character-based validation enforces the actual limit.

---

## Tuning Tips

- **Response length** controls dataset character. Short responses (50–150 chars)
  suit factual Q&A. Longer responses (200–500 chars) suit tutorials and explanations.
- **`--batch-size 3–5`** works best for SFT. Larger batches cause models to produce
  shorter, lower-quality responses to fit everything in one output.
- **Use `--examples-file`** whenever possible. Even one example dramatically improves
  format consistency across batches.
- **`--semantic-dedup` is strongly recommended** for SFT datasets. Instruction diversity
  directly determines how broadly the fine-tuned model generalizes.

---

## Resume Support

Re-run the exact same command to continue from where it left off. Existing instructions
are loaded into the dedup index on startup so no duplicates are introduced.

---

## Roadmap

- [x] Phase 1 — Classification datasets
- [x] Phase 2 — Tool calling / MCP datasets
- [x] Phase 3 — Instruction-following / SFT datasets
- [x] Phase 5.1 — Embedding-based semantic deduplication
- [ ] Phase 4 — RLHF preference datasets
- [ ] Phase 5.2 — Coverage tracker and curriculum generation
- [ ] Claude API backend
