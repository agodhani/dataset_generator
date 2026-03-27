# Dataset Generator — Phase 2: Tool Calling / MCP

Generate datasets where a user query maps to a structured tool call with typed arguments.
Used for training LLMs to call APIs, MCP servers, or function-calling interfaces.

---

## Output Format

Each line is a JSON object with three fields:

```jsonl
{"user_input": "What's the weather in Paris tomorrow?", "tool_name": "get_weather", "arguments": {"city": "Paris", "date": "2026-03-27"}}
{"user_input": "Book me a flight from London to Tokyo", "tool_name": "book_flight", "arguments": {"origin": "London", "destination": "Tokyo"}}
```

---

## Defining Your Tools

Tools are defined as a JSON array. Each tool has:

| Field | Required | Description |
|-------|----------|-------------|
| `name` | yes | Tool identifier (must be a valid function name) |
| `parameters` | yes | Object mapping parameter names to types |
| `description` | no | Short description sent to the model for context |

**Supported parameter types:** `str`, `int`, `float`, `bool`

### Example: `tools.json`

```json
[
  {
    "name": "get_weather",
    "description": "Get weather for a city on a given date",
    "parameters": {
      "city": "str",
      "date": "str"
    }
  },
  {
    "name": "book_flight",
    "description": "Book a flight between two cities",
    "parameters": {
      "origin": "str",
      "destination": "str"
    }
  },
  {
    "name": "set_reminder",
    "description": "Set a reminder for a specific time",
    "parameters": {
      "message": "str",
      "time": "str"
    }
  }
]
```

---

## Running the Generator

### From a tools file

```bash
uv run python main.py tool-call \
  --name "assistant-tools" \
  --tools tools.json \
  --total 500 \
  --output data/tool_calls.jsonl
```

### Inline JSON (quick testing)

```bash
uv run python main.py tool-call \
  --name "weather-bot" \
  --tools '[{"name":"get_weather","parameters":{"city":"str","date":"str"}}]' \
  --total 100 \
  --output data/weather.jsonl
```

---

## All Options

| Option | Default | Description |
|--------|---------|-------------|
| `--name` | *(required)* | Name for this task |
| `--tools` | *(required)* | Path to tools JSON file or inline JSON string |
| `--total` | *(required)* | Number of samples to generate |
| `--description` | `""` | Task context sent to the model |
| `--batch-size` | `5` | Samples requested per LLM call |
| `--workers` | `2` | Parallel LLM calls per round |
| `--output` | `output.jsonl` | Output file path |
| `--model` | `mistral` | Ollama model name |
| `--ollama-url` | `http://localhost:11434` | Ollama server URL |

> **Note:** `--batch-size` defaults to `5` here (vs `10` for classification) because tool-call
> generation is structurally stricter and models produce more invalid outputs at larger batch sizes.

---

## Examples

**Customer support assistant**
```bash
uv run python main.py tool-call \
  --name "support-tools" \
  --tools tools/support.json \
  --total 1000 \
  --description "Customer support assistant for an e-commerce platform" \
  --batch-size 5 \
  --workers 3 \
  --output data/support_tools.jsonl
```

**Home automation**
```bash
uv run python main.py tool-call \
  --name "smart-home" \
  --tools tools/smart_home.json \
  --total 500 \
  --description "Smart home voice assistant" \
  --output data/smart_home.jsonl
```

---

## How Validation Works

Each generated sample is checked against three rules before being saved:

1. **Structure** — must have `user_input`, `tool_name`, and `arguments` fields
2. **Tool existence** — `tool_name` must match one of the defined tools exactly
3. **Parameter conformance** — all required parameters must be present with the correct type

Samples that fail any check are silently discarded. The generator keeps running until
the target count of *valid* samples is reached.

---

## How Deduplication Works

Tool-call dedup is based on `user_input`. Two samples with the same user query
(case-insensitive, trimmed) are treated as duplicates regardless of which tool was called.
This prevents semantically identical queries from appearing multiple times in the dataset.

---

## Resume Support

Same as Phase 1 — re-run the exact same command to continue from where it left off.
Existing `user_input` values are loaded into the dedup index on startup.

---

## Prompt Sent to the Model

The generator builds a minimal, token-efficient prompt per batch:

```
TASK: tool_calling
CONTEXT: Customer support assistant for an e-commerce platform
COUNT: 5

TOOLS:
get_order_status(order_id:str) — Get the status of an order
cancel_order(order_id:str, reason:str) — Cancel an order
track_shipment(tracking_number:str) — Track a shipment

CONSTRAINTS:
- varied and realistic user phrasing
- use each tool roughly equally
- arguments must be plausible and internally consistent

OUTPUT: JSON array only — no extra text.
Example: [{"user_input": "...", "tool_name": "get_order_status", "arguments": {"order_id": "<str>"}}]
```

No examples from previous batches are included — keeping token cost flat across the entire run.

---

## Tuning Tips

- **More tools → smaller batch size.** With 5+ tools, drop `--batch-size` to `3–5`.
  Models struggle to distribute tool usage evenly in large batches.
- **Use `--description`** to give the model domain context. Without it, argument values
  tend to be generic (e.g. `"city": "New York"` every time).
- **Type mismatches** are the most common validation failure. If you see many failed rounds,
  check that parameter types are correct and consider simplifying to `str` for everything.

---

## Roadmap

- [x] Phase 1 — Classification datasets
- [x] Phase 2 — Tool calling / MCP datasets
- [ ] Phase 3 — Instruction-following / SFT datasets
- [ ] Phase 4 — RLHF preference datasets
- [ ] Embedding-based semantic deduplication (FAISS)
- [ ] Coverage tracker and curriculum generation
- [ ] Claude API backend
