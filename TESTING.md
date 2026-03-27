# Testing Guide

End-to-end test procedure for all four dataset types. Tests are designed to be
fast (10–20 samples each) — enough to verify the full pipeline before committing
to larger generation runs.

---

## Prerequisites

**1. Ollama must be running with a model pulled:**
```bash
# Check Ollama is up
curl -s http://localhost:11434/api/tags | python3 -m json.tool

# Pull mistral if not already available
ollama pull mistral

# Confirm model is available
ollama list
```

**2. Dependencies must be installed:**
```bash
uv sync
```

**3. Working directory must be the project root:**
```bash
cd /path/to/dataset_generator
```

---

## Step 1 — Classification (20 samples)

```bash
uv run python main.py classify \
  --name "sentiment-test" \
  --labels "positive,negative,neutral" \
  --total 20 \
  --output tests/outputs/classify_test.jsonl
```

**Inspect output:**
```bash
uv run python scripts/quality_check.py tests/outputs/classify_test.jsonl --samples 3
```

**What to look for:**
- Total samples = 20
- All 3 labels present in the distribution table
- No label above 50% or below 10% (extreme skew = prompt issue)
- Uniqueness rate = 100%
- Sample previews contain realistic full sentences, not empty strings or single words

**Red flags:**
| Symptom | Cause | Fix |
|---------|-------|-----|
| A label at 0% | Model ignoring that label | Add `--description` or reduce `--batch-size` |
| Uniqueness < 100% | Unexpected — dedup is always on | Check for malformed output lines |
| Empty `input` values | Model returning partial JSON | Reduce `--batch-size` to 5 |

---

## Step 2 — Tool Calling (15 samples)

```bash
uv run python main.py tool-call \
  --name "tool-test" \
  --tools tests/fixtures/tools_sample.json \
  --total 15 \
  --output tests/outputs/tool_test.jsonl
```

**Inspect output:**
```bash
uv run python scripts/quality_check.py tests/outputs/tool_test.jsonl --samples 3
```

The fixture defines two tools:
- `get_weather(city: str, unit: str)` — weather lookup
- `convert_units(value: float, from_unit: str, to_unit: str)` — unit conversion

**What to look for:**
- Both tools appear in the distribution table (at least 1 sample each)
- Sample preview `arguments` dicts have the correct keys for each tool
- No exact duplicate `user_input` values

**Red flags:**
| Symptom | Cause | Fix |
|---------|-------|-----|
| Only 1 tool appears | Small N; model biased to dominant tool | Normal at 15 samples; re-run or add `--description` |
| `arguments` has wrong keys | Model hallucinating param names | Use more specific tool `description` fields |
| Many "Round produced 0 valid samples" warnings | Type mismatch on `value: float` | Ensure model outputs a number, not a string |

---

## Step 3 — SFT (15 samples)

**Without few-shot examples:**
```bash
uv run python main.py sft \
  --name "python-sft-test" \
  --topic "Python programming" \
  --total 15 \
  --output tests/outputs/sft_test.jsonl
```

**With few-shot examples (recommended):**
```bash
uv run python main.py sft \
  --name "python-sft-examples-test" \
  --topic "Python programming" \
  --total 15 \
  --examples-file tests/fixtures/examples_sample.json \
  --output tests/outputs/sft_examples_test.jsonl
```

**Inspect output:**
```bash
uv run python scripts/quality_check.py tests/outputs/sft_test.jsonl --samples 3
```

**What to look for:**
- `response` min ≥ 50 chars, max ≤ 500 chars (validator enforces this)
- Instruction styles are varied in previews (questions, commands, requests)
- Uniqueness rate = 100%
- Responses are coherent and directly answer the instruction

**Red flags:**
| Symptom | Cause | Fix |
|---------|-------|-----|
| `response` min < 50 | Model generating one-liners | Increase `--min-response-len` or add examples |
| All instructions start with "How do I..." | Lack of prompt diversity | Add `--description` with style guidance |
| Low sample count after many rounds | Response length filter too strict | Widen `--min-response-len` / `--max-response-len` |

---

## Step 4 — RLHF (10 samples)

> **Note:** RLHF is the most expensive pipeline — each sample requires 4 LLM calls
> (generate prompts → response A → response B → judge). 10 samples = ~40+ Ollama calls.

```bash
uv run python main.py rlhf \
  --name "genknowledge-test" \
  --topic "general knowledge" \
  --total 10 \
  --output tests/outputs/rlhf_test.jsonl
```

**Inspect output:**
```bash
uv run python scripts/quality_check.py tests/outputs/rlhf_test.jsonl --samples 3
```

**What to look for:**
- `avg_len_diff` > 0 (chosen and rejected are not the same length — basic sanity check)
- Sample previews show `chosen` and `rejected` are visibly different in content
- Prompts are open-ended questions (not yes/no)
- Uniqueness rate = 100% on prompts

**Red flags:**
| Symptom | Cause | Fix |
|---------|-------|-----|
| `avg_len_diff` near 0 | Judge not producing quality differentiation | Use a larger model; `mistral` is marginal for judging |
| Fewer samples than expected after long wait | RLHF pipeline is slow by design | Normal — reduce `--batch-size 2` for faster iteration |
| `chosen` and `rejected` identical in previews | Validation passed but responses are near-identical | Increase `--min-response-len` for more content |

---

## Step 5 — Semantic Diversity Score (optional)

Run on the SFT output as the canonical diversity check (richest vocabulary for embedding analysis):

```bash
uv run python scripts/quality_check.py tests/outputs/sft_test.jsonl \
  --semantic \
  --samples 0
```

**What to look for:**
- Diversity score printed between 0 and 1
- Score > 0.3 for a focused topic (Python programming) at 15 samples is a healthy baseline
- Score > 0.5 indicates strong topical spread

**Interpreting the score:**
| Score range | Interpretation | Action |
|-------------|---------------|--------|
| > 0.5 | High diversity — good coverage | No action needed |
| 0.3–0.5 | Moderate diversity — acceptable for focused domains | Add `--semantic-dedup` for larger runs |
| 0.2–0.3 | Low diversity — instructions clustering | Use `--semantic-dedup` and add `--description` |
| < 0.2 | Very low — near-duplicate instructions dominating | Use `--semantic-dedup --similarity-threshold 0.75` |

---

## Quality Check Reference

```bash
uv run python scripts/quality_check.py <file> [OPTIONS]
```

| Option | Default | Description |
|--------|---------|-------------|
| `--samples` / `-n` | `3` | Number of random sample previews |
| `--semantic` | off | Compute semantic diversity score |
| `--embedding-model` | `all-MiniLM-L6-v2` | Model for semantic embeddings |
| `--semantic-sample` | `100` | Max vectors used for pairwise cosine |

The script auto-detects the dataset type from field names — no flags needed.

---

## Running All Steps in Sequence

```bash
# Step 1: Classification
uv run python main.py classify \
  --name "sentiment-test" --labels "positive,negative,neutral" \
  --total 20 --output tests/outputs/classify_test.jsonl
uv run python scripts/quality_check.py tests/outputs/classify_test.jsonl --samples 3

# Step 2: Tool calling
uv run python main.py tool-call \
  --name "tool-test" --tools tests/fixtures/tools_sample.json \
  --total 15 --output tests/outputs/tool_test.jsonl
uv run python scripts/quality_check.py tests/outputs/tool_test.jsonl --samples 3

# Step 3: SFT
uv run python main.py sft \
  --name "python-sft-test" --topic "Python programming" \
  --total 15 --examples-file tests/fixtures/examples_sample.json \
  --output tests/outputs/sft_test.jsonl
uv run python scripts/quality_check.py tests/outputs/sft_test.jsonl --samples 3

# Step 4: RLHF
uv run python main.py rlhf \
  --name "genknowledge-test" --topic "general knowledge" \
  --total 10 --output tests/outputs/rlhf_test.jsonl
uv run python scripts/quality_check.py tests/outputs/rlhf_test.jsonl --samples 3

# Step 5: Semantic diversity
uv run python scripts/quality_check.py tests/outputs/sft_test.jsonl --semantic --samples 0
```

---

## Test Fixtures

| File | Used by | Description |
|------|---------|-------------|
| `tests/fixtures/tools_sample.json` | Step 2 | 2 tools: `get_weather`, `convert_units` |
| `tests/fixtures/examples_sample.json` | Step 3 | 2 Python SFT few-shot examples |

Output files are written to `tests/outputs/` (created automatically on first run).
