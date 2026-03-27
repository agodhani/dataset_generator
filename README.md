Below is a **full implementation plan** for a token-efficient, extensible dataset generator, starting with **classification** and expanding to **tool calling, SFT, and RLHF**. This is structured as an engineering blueprint you can execute directly.

---

# 0) High-Level System Design

You are building a **modular generation pipeline** with:

* strict separation of concerns
* stateless LLM calls
* externalized memory + indexing
* pluggable task types

---

## Core Architecture

```
/dataset-generator
  /core
  /tasks
  /llm
  /validation
  /storage
  /dedup
  /orchestration
  /configs
```

---

# 1) Phase 1 — Classification (MVP)

This establishes all foundational primitives.

---

## 1.1 Core Interfaces

### `TaskSpec` (input contract)

```python
class TaskSpec:
    name: str
    type: str  # "classification"
    labels: list[str]
    constraints: dict
    batch_size: int
    total_samples: int
```

---

### `GeneratedSample`

```python
class ClassificationSample:
    input: str
    label: str
```

---

---

## 1.2 Prompt Compiler (Token Optimization Layer)

File:

```
/core/prompt_compiler.py
```

```python
def compile_classification_prompt(spec: TaskSpec, batch_count: int) -> str:
    return f"""
TASK: classification
COUNT: {batch_count}

LABELS:
{chr(10).join(f"- {l}" for l in spec.labels)}

CONSTRAINTS:
- diverse phrasing
- realistic inputs
- balanced labels

OUTPUT:
JSON array of {{input, label}}
""".strip()
```

**Key design:**

* no examples unless explicitly requested
* no repetition across calls

---

## 1.3 LLM Adapter Layer

Abstract both Ollama and Claude

```
/llm/base.py
```

```python
class LLMClient:
    async def generate(self, prompt: str) -> str:
        raise NotImplementedError
```

---

### Ollama Implementation

```python
class OllamaClient(LLMClient):
    def __init__(self, model="mistral"):
        self.model = model

    async def generate(self, prompt: str):
        # use streaming OFF for simplicity initially
        return call_ollama_api(prompt, model=self.model)
```

---

### Claude Implementation

```python
class ClaudeClient(LLMClient):
    async def generate(self, prompt: str):
        return call_anthropic(prompt)
```

---

## 1.4 Batch Generator

```
/core/batch_generator.py
```

```python
async def generate_batch(llm, prompt):
    raw = await llm.generate(prompt)
    return json.loads(raw)
```

---

## 1.5 Validator (Deterministic)

```
/validation/classification.py
```

```python
def validate(sample, labels):
    if sample["label"] not in labels:
        return False
    if not sample["input"]:
        return False
    return True
```

---

## 1.6 Deduplication Layer

```
/dedup/hash_index.py
```

```python
import hashlib

def compute_hash(sample):
    normalized = sample["input"].strip().lower() + sample["label"]
    return hashlib.sha256(normalized.encode()).hexdigest()
```

Use:

```python
seen_hashes = set()
```

---

## 1.7 Storage (Append-Only)

```
/storage/jsonl_writer.py
```

```python
def append_batch(file_path, samples):
    with open(file_path, "a") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
```

---

## 1.8 Orchestrator

```
/orchestration/runner.py
```

```python
async def run_generation(spec, llm):
    total = 0

    while total < spec.total_samples:
        prompt = compile_classification_prompt(spec, spec.batch_size)

        batch = await generate_batch(llm, prompt)

        valid = []
        for s in batch:
            if validate(s, spec.labels):
                h = compute_hash(s)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    valid.append(s)

        append_batch("output.jsonl", valid)
        total += len(valid)
```

---

## 1.9 Parallelization (Critical)

Upgrade runner:

```python
tasks = [
    generate_batch(llm, prompt)
    for _ in range(num_workers)
]

results = await asyncio.gather(*tasks)
```

---

# 2) Phase 2 — Tool Calling / MCP

Now complexity increases.

---

## 2.1 TaskSpec Extension

```python
class ToolSpec:
    name: str
    schema: dict  # JSON schema

class MCPTaskSpec(TaskSpec):
    tools: list[ToolSpec]
```

---

## 2.2 Prompt Strategy Change

You MUST include tool schema, but compress:

```python
TOOLS:
get_weather(city:str, date:str)
book_flight(origin:str, destination:str)
```

---

## 2.3 Hybrid Generation (Critical Optimization)

Instead of generating full structure:

### Strategy:

* LLM generates `user_input`
* deterministic layer assigns tool + args

OR

* LLM generates both BUT validated strictly

---

## 2.4 JSON Schema Validation

Use:

```python
jsonschema.validate(instance=sample, schema=tool_schema)
```

---

## 2.5 Failure Handling

If invalid:

* retry with smaller batch
* or regenerate only failed samples

---

# 3) Phase 3 — SFT (Instruction → Response)

---

## 3.1 Prompt Needs Examples

```
EXAMPLES:
Instruction: ...
Response: ...
```

Keep:

* max 2 examples

---

## 3.2 Output Size Control

Add constraint:

```
MAX_TOKENS: 150
```

---

## 3.3 Validation

Heuristics:

```python
len(response) > min_len
len(response) < max_len
```

Optional:

* regex structure checks

---

## 3.4 Deduplication Upgrade

Add embeddings:

```python
embedding = model.encode(text)
```

Store in FAISS index.

---

# 4) Phase 4 — RLHF

---

## 4.1 Multi-Step Pipeline

```
/tasks/rlhf_pipeline.py
```

```python
prompt = generate_prompt()

response_a = generate_response(prompt)
response_b = generate_response(prompt)

score = judge(prompt, response_a, response_b)
```

---

## 4.2 Judge Model

Options:

* same LLM
* smaller scoring model

---

## 4.3 Output

```json
{
  "prompt": "...",
  "chosen": "...",
  "rejected": "..."
}
```

---

## 4.4 Cost Control

* reuse prompt across batches
* limit response length
* aggressive filtering

---

# 5) Advanced Systems (Add After MVP)

---

## 5.1 Embedding-Based Dedup

```
/dedup/semantic_index.py
```

* FAISS or Annoy
* reject if similarity > threshold

---

## 5.2 Coverage Tracker

```
/core/coverage.py
```

Track:

* label distribution
* difficulty
* input length

---

## 5.3 Curriculum Engine

```python
difficulty = current_phase
```

Adjust prompts:

* ambiguity
* noise
* complexity

---

## 5.4 Rejection Sampling

```python
if quality_score < threshold:
    discard
```

---

## 5.5 Self-Refinement (Optional)

```
generate → critique → regenerate
```

Only for:

* SFT
* RLHF

---

# 6) Ollama Optimization (24GB VRAM)

For Ollama:

### Use:

* quantized models (Q4/Q5)
* batch size: 5–15
* async concurrency: 2–4

Avoid:

* huge context windows
* long outputs

---

# 7) Execution Strategy

---

## Step-by-Step Build Order

### Step 1

* classification pipeline end-to-end

---

### Step 2

* async batching + parallel workers

---

### Step 3

* hash dedup + storage

---

### Step 4

* tool calling extension

---

### Step 5

* embedding dedup

---

### Step 6

* SFT support

---

### Step 7

* RLHF pipeline

---

# 8) What You’ll Have After

A system that:

* minimizes token usage via batching + compression
* avoids context bloat via externalization
* scales across dataset types
* runs locally or with APIs
* supports iterative improvement

---

