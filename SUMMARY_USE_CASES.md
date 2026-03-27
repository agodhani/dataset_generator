# Dataset Generator — Summary & Use Cases

## What This System Is

A local, modular dataset generation pipeline that uses a running Ollama instance (default model: `mistral`) to synthetically produce training data for LLM fine-tuning. It runs entirely offline, stores output in append-only JSONL files, and applies two layers of deduplication (exact SHA-256 hash + FAISS semantic similarity) to keep generated data clean and diverse.

The generator does **not** train a model — it produces the datasets that a training pipeline would consume.

---

## What It Produces

Four dataset types are supported. All output is JSONL, one record per line.

### 1. Classification (`classify`)
```json
{"input": "The package arrived damaged.", "label": "negative"}
```
- User-defined labels (e.g. sentiment, intent, topic)
- Balanced label distribution enforced by prompt
- **Training use:** fine-tune a model to assign discrete categories to text inputs

### 2. Tool Calling (`tool-call`)
```json
{
  "user_input": "What's the weather in Paris right now?",
  "tool_name": "get_weather",
  "arguments": {"city": "Paris", "unit": "celsius"}
}
```
- Tools defined in a JSON schema (name, description, typed parameters)
- Arguments are type-validated against the schema at generation time
- **Training use:** teach a model when and how to invoke external tools/APIs (function calling)

### 3. Supervised Fine-Tuning / SFT (`sft`)
```json
{
  "instruction": "Write a Python function that checks if a list is sorted.",
  "response": "def is_sorted(lst):\n    return lst == sorted(lst)"
}
```
- Topic-driven instruction generation with optional few-shot examples
- Response length bounds enforced (default 50–500 chars)
- **Training use:** instruction-following fine-tuning (the standard SFT stage before any RLHF)

### 4. RLHF Preference Pairs (`rlhf`)
```json
{
  "prompt": "Explain what a decorator does in Python.",
  "chosen": "A decorator wraps a function to extend its behavior...",
  "rejected": "Decorators are used in Python."
}
```
- Multi-step pipeline: generate prompt → generate two responses in parallel → judge picks winner
- The same Ollama model acts as judge (or swap in a stronger model)
- **Training use:** preference learning — DPO, PPO, reward model training, or any method consuming (prompt, chosen, rejected) triples

---

## Deduplication Built In

Both exact and semantic deduplication run automatically on every dataset type:
- **Exact:** SHA-256 hash on the key field (input, instruction, user_input, prompt) — filters rewording-identical samples
- **Semantic:** FAISS cosine similarity via sentence-transformers — filters paraphrases above a configurable threshold (default 0.85)

This means generated datasets have measurably higher diversity, which matters for generalization during fine-tuning.

---

## Model & Infrastructure Context

| Item | Current Setup |
|------|--------------|
| Generation model | `mistral` via Ollama (local, no API cost) |
| LLM interface | Abstract — swap in Claude or any OpenAI-compatible endpoint |
| Output format | JSONL (universally accepted by HuggingFace, Axolotl, LLaMA-Factory, etc.) |
| Resume support | Yes — re-running appends without re-generating existing samples |
| Parallelism | `asyncio.gather` with configurable worker count |

---

## Training Pathway Options (for RLVR Discussion)

The datasets this system produces map directly to the following training paradigms:

### Standard SFT → then RLHF
- Use `sft` output for the SFT warm-up stage
- Use `rlhf` output to train a reward model or directly apply DPO
- Typical entry point for local fine-tuning with Axolotl or LLaMA-Factory

### Direct Preference Optimization (DPO)
- `rlhf` output is DPO-ready: `(prompt, chosen, rejected)` is the exact format expected
- No reward model needed — train directly on preference pairs
- Works well with smaller models like `mistral-7B`

### Reward Model Training
- Use `rlhf` preference pairs to train a separate scoring model
- That reward model can then be used in a PPO loop or as a filter for rejection sampling

### RLVR (Reinforcement Learning from Verifiable Rewards)
- Most directly applicable to the `sft` and `tool-call` outputs
- `tool-call` data provides ground-truth structured outputs (tool name + typed arguments) that can serve as verifiable reward signals — a generated call is correct or it isn't
- `classify` labels are fully verifiable — useful for training a model to classify under RLVR if paired with a ground-truth checker
- `rlhf` preference pairs as-is use a model judge (not verifiable); to convert to RLVR you would replace the judge step with a deterministic correctness checker (e.g. unit tests, schema validation, exact match)

### Rejection Sampling Fine-Tuning (RFT)
- Generate large `sft` datasets, score responses with a reward signal (external or model-based), keep only high-scoring samples
- This system's quality check script (`scripts/quality_check.py`) provides diversity metrics to audit sampled output before committing to a training run

---

## Key Numbers for Sizing Conversations

| Dataset Type | LLM Calls per N Samples | Relative Cost |
|--------------|-------------------------|---------------|
| Classification | ~N / batch_size | cheapest |
| Tool Calling | ~N / batch_size | cheap |
| SFT | ~N / batch_size | cheap |
| RLHF | ~4× N / batch_size | most expensive |

Default batch size is 10 for classification/tool-call/SFT, 3 for RLHF.

---

## What This System Does NOT Do

- Does not train or fine-tune any model
- Does not serve a model or expose an API
- Does not evaluate a trained model's outputs
- RLHF judge is a model judge (not a verifiable reward) — RLVR requires replacing the judge with a deterministic correctness signal
