# Technical Reference

In-depth documentation of every component, design decision, and data flow in the
dataset generator. Covers all four generation phases, the deduplication system, and
the quality check tooling.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [Core Abstractions](#2-core-abstractions)
3. [Phase 1 — Classification](#3-phase-1--classification)
4. [Phase 2 — Tool Calling / MCP](#4-phase-2--tool-calling--mcp)
5. [Phase 3 — SFT (Instruction → Response)](#5-phase-3--sft-instruction--response)
6. [Phase 4 — RLHF (Preference Dataset)](#6-phase-4--rlhf-preference-dataset)
7. [Phase 5 — Embedding-Based Deduplication](#7-phase-5--embedding-based-deduplication)
8. [LLM Adapter Layer](#8-llm-adapter-layer)
9. [Deduplication System](#9-deduplication-system)
10. [Storage Layer](#10-storage-layer)
11. [Orchestration & Batching](#11-orchestration--batching)
12. [Quality Check Script](#12-quality-check-script)
13. [Token Efficiency Design](#13-token-efficiency-design)

---

## 1. Architecture Overview

The system is a modular, async pipeline with strict separation between:

```
CLI (main.py)
    │
    ▼
TaskSpec (tasks/*.py)          ← user-defined constraints
    │
    ▼
Prompt Compiler                ← converts spec → minimal LLM prompt
(core/prompt_compiler.py)
    │
    ▼
LLM Adapter (llm/*.py)         ← stateless HTTP call to Ollama or Claude
    │
    ▼
Batch Generator                ← parses JSON array from raw LLM text
(core/batch_generator.py)
    │
    ▼
Validator (validation/*.py)    ← deterministic field + constraint checks
    │
    ▼
HashIndex (dedup/hash_index.py)         ← O(1) exact-match dedup
    │
    ▼
SemanticIndex (dedup/semantic_index.py) ← cosine similarity near-dedup (optional)
    │
    ▼
JsonlWriter (storage/jsonl_writer.py)   ← append-only JSONL output
```

The orchestration layer (`orchestration/runner.py`) drives the outer loop, spawning
`asyncio.gather` batches of parallel LLM calls and running each output through the
above pipeline until the target sample count is reached.

---

## 2. Core Abstractions

### `TaskSpec` (per-phase dataclass in `tasks/`)

Each dataset type has its own spec class. All specs contain at minimum:
- `name: str` — identifier for the run
- `batch_size: int` — samples requested per LLM call
- `total_samples: int` — target count
- `constraints: list[str]` — generation guidance sent verbatim to the LLM

Spec classes never contain generation logic — they are pure data containers.

### `LLMClient` (`llm/base.py`)

Abstract base class with a single method:
```python
async def generate(self, prompt: str) -> str
```
All LLM interaction is channeled through this interface. The orchestrator has no
knowledge of which backend is in use.

### Prompt Compiler (`core/prompt_compiler.py`)

One function per dataset type. Each function takes a spec and a batch count and
returns a single string prompt. No state is maintained between calls — every prompt
is self-contained and token-minimal.

### Batch Generator (`core/batch_generator.py`)

```python
async def generate_batch(llm: LLMClient, prompt: str) -> list[dict]
```
Calls the LLM, then extracts the outermost JSON array from the raw response by
finding the first `[` and last `]` and attempting `json.loads`. Returns an empty
list on any parse failure — the orchestrator handles retries via the failed-round
counter rather than per-call retry loops.

---

## 3. Phase 1 — Classification

**Task:** Generate `(input, label)` pairs where the label is drawn from a fixed
user-defined set.

**Spec:** `tasks/classification.py:TaskSpec`
```python
name: str
type: str = "classification"
labels: list[str]              # e.g. ["positive", "negative", "neutral"]
batch_size: int = 10
total_samples: int
description: str = ""
constraints: list[str]         # defaults: diverse phrasing, realistic inputs, balanced labels
```

**Prompt structure** (`compile_classification_prompt`):
```
TASK: classification
CONTEXT: <description>          ← omitted if empty
COUNT: <batch_size>

LABELS:
- positive
- negative
- neutral

CONSTRAINTS:
- diverse phrasing
- realistic inputs
- balanced labels across all provided labels

OUTPUT: JSON array only — no extra text.
Example: [{"input": "...", "label": "..."}]
```

No few-shot examples are included. The label list and constraints are the only
guidance. This keeps token cost proportional to label count, not dataset size.

**Validation** (`validation/classification.py:validate`):
1. Must be a `dict`
2. Must have `input` and `label` keys
3. Both must be `str`
4. `input` must be non-empty after strip
5. `label` must be exactly in the provided label list (case-sensitive)

**Deduplication key:** `input.strip().lower() + "|" + label.strip().lower()`

**Output format:**
```jsonl
{"input": "This product is amazing!", "label": "positive"}
```

---

## 4. Phase 2 — Tool Calling / MCP

**Task:** Generate `(user_input, tool_name, arguments)` triples where the model
chooses the correct tool and produces typed arguments from a natural language query.

**Spec:** `tasks/tool_calling.py:MCPTaskSpec`
```python
name: str
tools: list[ToolSpec]          # each has name, parameters: dict[str,str], description
batch_size: int = 5
total_samples: int
type: str = "tool_calling"
description: str = ""
constraints: list[str]
```

```python
class ToolSpec:
    name: str
    parameters: dict[str, str]  # param_name -> type ("str", "int", "float", "bool")
    description: str = ""
```

**Prompt structure** (`compile_tool_calling_prompt`):
```
TASK: tool_calling
CONTEXT: <description>
COUNT: <batch_size>

TOOLS:
get_weather(city:str, unit:str) — Retrieve current weather conditions
convert_units(value:float, from_unit:str, to_unit:str) — Convert a value

CONSTRAINTS:
- varied and realistic user phrasing
- use each tool roughly equally
- arguments must be plausible and internally consistent

OUTPUT: JSON array only — no extra text.
Example: [{"user_input": "...", "tool_name": "get_weather", "arguments": {"city": "<str>", "unit": "<str>"}}]
```

Tool schemas are compressed to `name(param:type, ...)` notation — significantly
more token-efficient than full JSON Schema representations.

**Validation** (`validation/tool_calling.py:validate_tool_call`):
1. Must be a `dict` with `user_input`, `tool_name`, `arguments`
2. `user_input` must be non-empty `str`
3. `arguments` must be a `dict`
4. `tool_name` must match one of the defined `ToolSpec` names exactly
5. Every parameter declared in that tool's spec must be present in `arguments`
6. Each argument's Python type must match the declared type via `_TYPE_MAP`:
   `{str, string → str; int, integer → int; float, number → float; bool, boolean → bool}`

**Deduplication key:** `user_input.strip().lower()`

**Output format:**
```jsonl
{"user_input": "What's the weather in Paris?", "tool_name": "get_weather", "arguments": {"city": "Paris", "unit": "celsius"}}
```

---

## 5. Phase 3 — SFT (Instruction → Response)

**Task:** Generate `(instruction, response)` pairs for supervised fine-tuning of
chat and assistant models.

**Spec:** `tasks/sft.py:SFTTaskSpec`
```python
name: str
topic: str                     # domain context, e.g. "Python programming"
batch_size: int = 5
total_samples: int
type: str = "sft"
description: str = ""
examples: list[SFTExample]     # up to 2 few-shot examples
min_response_len: int = 50     # character-based lower bound
max_response_len: int = 500    # character-based upper bound
constraints: list[str]
```

**Prompt structure** (`compile_sft_prompt`):
```
TASK: instruction_following
TOPIC: Python programming
CONTEXT: <description>
COUNT: 5
MAX_RESPONSE_TOKENS: 125       ← derived: max_response_len // 4

EXAMPLES:                      ← omitted if no examples provided
Instruction: How do I reverse a string?
Response: Use slicing: s[::-1]...

Instruction: Write a prime checker.
Response: def is_prime(n):...

CONSTRAINTS:
- instruction must be clear and specific
- response must directly and completely address the instruction
- vary instruction styles: questions, commands, requests

OUTPUT: JSON array only — no extra text.
Example: [{"instruction": "...", "response": "..."}]
```

Key design decisions:
- `MAX_RESPONSE_TOKENS` is a hint to the model (not enforced by the LLM) derived
  as `max_response_len // 4`. Actual enforcement is done by the character-length
  validator.
- Only the first 2 examples from the examples list are included — adding more
  would increase token cost per call linearly without meaningful quality gain.
- No previously generated samples are included in the prompt. Token cost is
  therefore flat across the entire run regardless of dataset size.

**Validation** (`validation/sft.py:validate_sft`):
1. Must be a `dict` with `instruction` and `response`
2. Both must be non-empty `str` after strip
3. `len(response.strip())` must be within `[min_response_len, max_response_len]`

**Deduplication key:** `instruction.strip().lower()`

**Output format:**
```jsonl
{"instruction": "How do I read a file in Python?", "response": "Use open() with a context manager..."}
```

---

## 6. Phase 4 — RLHF (Preference Dataset)

**Task:** Generate `(prompt, chosen, rejected)` triples where `chosen` and
`rejected` are two responses to the same prompt, ranked by a judge.

This phase is structurally different from the others — it requires a **multi-step
pipeline** per sample rather than a single LLM call.

**Spec:** `tasks/rlhf.py:RLHFTaskSpec`
```python
name: str
topic: str
batch_size: int = 3            # prompts per pipeline round
total_samples: int
type: str = "rlhf"
description: str = ""
min_response_len: int = 50
max_response_len: int = 400
constraints: list[str]
```

**Pipeline** (`orchestration/runner.py:run_rlhf._pipeline`):

Each `_pipeline()` coroutine runs four sequential LLM calls:

**Step 1 — Prompt generation** (`compile_rlhf_prompt_generator`):
```
TASK: generate_prompts
TOPIC: general knowledge
COUNT: 3

CONSTRAINTS:
- prompts should be open-ended with room for meaningfully different responses
- responses should be distinguishable in quality, depth, or accuracy

OUTPUT: JSON array of strings — no extra text.
Example: ["...", "..."]
```

**Step 2 — Response generation × 2 (parallel)**
Two calls run simultaneously via `asyncio.gather`, each receiving the same prompt
list via `compile_rlhf_response_generator`:
```
TASK: generate_responses
COUNT: 3
MAX_RESPONSE_TOKENS: 100

Write a direct, high-quality response to each prompt below.

PROMPTS:
1. What is the speed of light?
2. Explain the water cycle.
3. Why do seasons change?

OUTPUT: JSON array of strings (one per prompt, same order) — no extra text.
```

**Step 3 — Judge** (`compile_rlhf_judge`):
```
TASK: judge_responses
COUNT: 3

For each item choose the response that is more helpful, accurate, and well-written.

ITEMS:
1. Prompt: What is the speed of light?
   A: Light travels at approximately 299,792 km/s in a vacuum...
   B: The speed of light is very fast.

OUTPUT: JSON array of "A" or "B" (one per item, same order) — no extra text.
Example: ["A", "B"]
```

The judgment maps to `chosen`/`rejected`: `A` → `chosen = resp_a, rejected = resp_b`.

**Parallelism:**
Multiple `_pipeline()` coroutines run via `asyncio.gather` (controlled by
`--workers`). Each pipeline is independent — the dedup check happens after all
pipelines return, in the main loop.

**LLM call cost per sample:**
```
1 prompt gen call + 2 response gen calls + 1 judge call = 4 calls per batch_size prompts
= 4 / batch_size calls per sample
At batch_size=3: ~1.33 calls per sample (plus overhead)
```

**Validation** (`validation/rlhf.py:validate_rlhf`):
1. Must be a `dict` with `prompt`, `chosen`, `rejected`
2. All three must be non-empty `str`
3. `chosen.strip() != rejected.strip()` — must be distinguishably different
4. Both `chosen` and `rejected` length within `[min_response_len, max_response_len]`

**Deduplication key:** `prompt.strip().lower()`

**Output format:**
```jsonl
{"prompt": "Explain gravity.", "chosen": "Gravity is the fundamental force...", "rejected": "Gravity makes things fall."}
```

---

## 7. Phase 5 — Embedding-Based Deduplication

**Motivation:** Hash-based dedup catches only exact duplicates. Paraphrased inputs
like *"What's the weather in Paris?"* and *"How's the weather in Paris today?"*
pass hash dedup but reduce dataset diversity. Semantic dedup catches these.

**Implementation:** `dedup/semantic_index.py:SemanticIndex`

**Architecture:**
- **Encoder:** `sentence-transformers` with `normalize_embeddings=True` produces
  unit-length L2 vectors. This means the inner product of two vectors equals their
  cosine similarity.
- **Index:** `faiss.IndexFlatIP` (flat inner product index). Since vectors are
  unit-normalized, IP search = cosine similarity search.
- **Query:** `index.search(embedding, k=1)` returns the single nearest neighbor.
  If `distance[0][0] >= threshold`, the sample is rejected as a near-duplicate.

**Cosine similarity as inner product:**
```
cos(a, b) = (a · b) / (|a| |b|)
```
When `|a| = |b| = 1` (unit vectors): `cos(a, b) = a · b`

This is why `normalize_embeddings=True` is critical — it enables the IndexFlatIP
shortcut.

**Threshold interpretation:**
- `0.95+`: catches only near-exact rewrites
- `0.85` (default): catches paraphrases and synonym substitutions
- `0.75`: catches topically similar sentences regardless of surface form

**Resume support:** On startup, `load_from_file()` re-encodes all existing samples
in batch and adds their embeddings to the FAISS index. Batch encoding is used for
efficiency (`model.encode(texts)` on a list is faster than N individual calls).

**Integration with runners:**
```python
# hash check first (O(1))
if hash_index.is_duplicate(sample):
    continue
# semantic check second (O(d) encode + O(log n) search)
if sem_index is not None and sem_index.is_duplicate(sample):
    continue
# accept: add to both indexes
hash_index.add(sample)
sem_index.add(sample)
```

The two-layer design means semantic dedup only runs on samples that survive exact
dedup — avoiding unnecessary embedding computation on exact duplicates.

**Key field per type** (matches runner `key_fn` lambdas):
| Type | Key field |
|------|-----------|
| classification | `input` |
| tool_calling | `user_input` |
| sft | `instruction` |
| rlhf | `prompt` |

---

## 8. LLM Adapter Layer

**Abstract interface:** `llm/base.py:LLMClient`
```python
class LLMClient(ABC):
    async def generate(self, prompt: str) -> str: ...
```

**Ollama** (`llm/ollama_client.py:OllamaClient`):
- Uses `httpx.AsyncClient` with `timeout=120.0`
- Calls `POST /api/generate` with `{"model": ..., "prompt": ..., "stream": false}`
- Each call creates and closes its own `httpx.AsyncClient` — correct for Phase 1–4
  where multiple workers issue concurrent calls
- `base_url` defaults to `http://localhost:11434`

**Claude** (`llm/claude_client.py:ClaudeClient`):
- Stub class — raises `NotImplementedError`
- Accepts `api_key` and `model` parameters in `__init__` for future wiring
- Recommended model: `claude-sonnet-4-6`

The `LLMClient` abstraction means switching backends requires changing only the
`llm = OllamaClient(...)` line in the CLI command — no changes to any runner,
prompt compiler, or validator.

---

## 9. Deduplication System

### Hash Index (`dedup/hash_index.py:HashIndex`)

**Storage:** Python `set[str]` of SHA-256 hex digests. O(1) lookup.

**Key function:**
```python
# Default (classification):
normalized = sample["input"].strip().lower() + "|" + sample["label"].strip().lower()

# Custom (passed via key_fn):
normalized = key_fn(sample)  # e.g. lambda s: s.get("user_input", "").strip().lower()
```

The `key_fn` parameter makes `HashIndex` reusable across all dataset types without
subclassing.

**Resume support:** `load_from_file(path)` reads the existing JSONL line by line,
parses each record, calls `self.add(sample)`, and returns the count. The runner
uses this count as the initial `total_written` value.

### Semantic Index (`dedup/semantic_index.py:SemanticIndex`)

See [Phase 5](#7-phase-5--embedding-based-deduplication) above for full details.

**Lazy model loading:** The `SentenceTransformer` model is not loaded until the
first call to `is_duplicate()` or `add()`. This avoids loading a ~80MB model if
the user does not pass `--semantic-dedup`.

---

## 10. Storage Layer

**`storage/jsonl_writer.py:JsonlWriter`**

```python
class JsonlWriter:
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def append_batch(self, samples: list[dict]) -> None:
        with open(self.file_path, "a") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
```

Key properties:
- **Append-only:** Opens in `"a"` mode. Safe for resumable runs — interrupted
  generation leaves the file in a valid state.
- **Unbuffered writes:** The file is closed after each batch. Samples written
  before a crash are preserved.
- **Auto-creates parent directories:** `mkdir(parents=True, exist_ok=True)` means
  `--output data/subdir/file.jsonl` works without manual directory creation.
- **One JSON object per line:** Standard JSONL format — compatible with HuggingFace
  `datasets.load_dataset("json", data_files=...)`.

---

## 11. Orchestration & Batching

**`orchestration/runner.py`** contains four async functions: `run_classification`,
`run_tool_calling`, `run_sft`, `run_rlhf`.

**Shared loop structure** (classification, tool-call, SFT):
```
while total_written < spec.total_samples:
    prompt = compile_*(spec, spec.batch_size)
    tasks = [generate_batch(llm, prompt) for _ in range(num_workers)]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    for batch in results:
        for sample in batch:
            if validate(...) and not hash_dedup and not sem_dedup:
                write + count

    if round produced 0 valid samples:
        failed_rounds += 1
        if failed_rounds >= 10: break
    else:
        failed_rounds = 0
```

**RLHF loop structure** (different — uses `_pipeline()` inner coroutine):
```
while total_written < spec.total_samples:
    pipelines = [_pipeline() for _ in range(num_workers)]
    all_results = await asyncio.gather(*pipelines, return_exceptions=True)

    for results in all_results:
        for sample in results:
            if not hash_dedup and not sem_dedup:
                write + count
```

**Parallelism model:**
`asyncio.gather` runs all worker coroutines concurrently in a single OS thread via
cooperative multitasking. Since each coroutine `await`s on HTTP I/O (the Ollama
call), other coroutines run while one is waiting. This achieves true I/O parallelism
without the overhead of threading or multiprocessing.

For CPU-bound work (embedding computation in SemanticIndex), this remains on a
single thread. For large datasets with `--semantic-dedup`, the embedding calls
become the bottleneck at high sample counts — acceptable given that the LLM calls
are typically far slower.

**Fail-safe:** `MAX_FAILED_ROUNDS = 10`. If 10 consecutive rounds produce zero
valid samples (due to LLM errors, JSON parse failures, or validation rejections),
the runner stops and prints an error. This prevents infinite loops when the model
is misconfigured or unavailable.

**Progress display:** `rich.progress.Progress` with `SpinnerColumn`,
`BarColumn`, and `MofNCompleteColumn`. The progress bar is initialized with
`total_written` (from resume) so it accurately reflects work across sessions.

---

## 12. Quality Check Script

**`scripts/quality_check.py`** — standalone, no project imports.

**Auto-detection:** Inspects field names of the first valid JSON record using a
priority-ordered check:
1. `{prompt, chosen, rejected}` → `rlhf`
2. `{instruction, response}` → `sft`
3. `{user_input, tool_name, arguments}` → `tool_calling`
4. `{input, label}` → `classification`

**Metrics computed per type:**

| Type | Metrics |
|------|---------|
| classification | label Counter, label %, avg/min/max input length, exact dup count |
| tool_calling | tool_name Counter, tool %, avg/min/max user_input length, exact dup count |
| sft | avg/min/max instruction length, avg/min/max response length, exact dup count |
| rlhf | avg/min/max for prompt/chosen/rejected lengths, avg `\|chosen_len - rejected_len\|`, exact dup count |

**Duplicate detection:** Uses `collections.Counter` on the key field — not the
`HashIndex` class. Reimplemented as a simple count to keep the script standalone.

**Semantic diversity** (when `--semantic`):
```python
embeddings = model.encode(texts, normalize_embeddings=True)  # shape (n, d)
sim_matrix = embeddings @ embeddings.T                        # pairwise cosine
upper = upper_triangle(sim_matrix, exclude_diagonal=True)
diversity_score = 1.0 - mean(upper)
```
The matrix computation is capped to `--semantic-sample` vectors (default 100) to
bound the O(n²) cost. At 100 samples, the matrix is 100×100 = 10,000 similarity
values, computed in microseconds with numpy.

**Output rendering:** All tables use `rich.table.Table` and `rich.panel.Panel`.
Follows the same visual style as `main.py` and `runner.py`.

---

## 13. Token Efficiency Design

Every design decision in the prompt compiler is motivated by minimizing tokens per
LLM call while preserving generation quality.

**What is NOT sent to the LLM:**
- Previously generated samples (no rolling history)
- Full JSON Schema for tools (compressed to `name(param:type, ...)` notation)
- More than 2 few-shot examples
- System prompts or role-play framing

**What IS sent:**
- Task type tag (`TASK: classification`) — minimal context anchor
- `COUNT: N` — single integer telling the model batch size
- Task-specific context: labels (classification), tool sigs (tool-call), topic
  (SFT/RLHF), optional description
- Constraints list — user-defined, typically 2–3 lines
- One example of the output format — models are significantly more reliable with
  a concrete output example

**Effect:** Token cost per call is proportional to spec complexity (number of
labels, number of tools, length of description) — not to dataset size. Generating
sample 1 and sample 10,000 costs the same tokens per call.

**Batch size trade-off:**
Larger batches reduce the number of LLM calls (better throughput) but increase
output token count per call and reduce per-sample quality (models produce shorter,
lower-quality responses when asked to generate many at once). Defaults are tuned
per type:

| Type | Default batch_size | Rationale |
|------|--------------------|-----------|
| classify | 10 | Simple structure, high model reliability |
| tool-call | 5 | Strict type requirements increase failure rate at larger batches |
| sft | 5 | Response quality degrades at large batches |
| rlhf | 3 | Each prompt feeds 2 response calls + 1 judge; compound cost |

**Async parallelism:**
The `--workers` flag controls how many LLM calls run simultaneously per loop
iteration. This multiplies throughput linearly up to the Ollama server's concurrency
limit. On a 24GB VRAM machine with a Q4 model, `--workers 2–3` is recommended to
avoid GPU memory pressure from multiple simultaneous inference requests.
