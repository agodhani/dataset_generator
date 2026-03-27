# Dataset Generator — Phase 5: Semantic Deduplication

Semantic deduplication uses sentence embeddings and FAISS nearest-neighbor search to
detect and discard inputs that are *meaningfully* the same, even when they are phrased differently.

---

## Why Hash Dedup Alone Is Not Enough

The hash-based dedup built in Phase 1 works by computing a SHA-256 hash of the normalized
input text. Two samples only match if they are character-for-character identical
(after lowercasing and trimming).

This means all of the following would pass as *distinct* samples:

```
"What is the weather in Paris?"
"What's the weather like in Paris?"
"How is the weather in Paris today?"
"Tell me the weather for Paris"
"Paris weather?"
```

In a dataset of 10,000+ samples, paraphrased duplicates like these silently inflate the count,
create class imbalance within topics, and reduce the diversity the model actually trains on.
Fine-tuned models overfit to phrasing patterns rather than learning the underlying concept.

---

## How Semantic Deduplication Works

1. **Embed** — each sample's input text is converted to a dense vector (embedding) using a
   sentence transformer model. Semantically similar sentences produce vectors that are close
   together in vector space.

2. **Search** — before accepting a new sample, FAISS searches the index for the nearest
   existing embedding using cosine similarity.

3. **Filter** — if the nearest match exceeds the similarity threshold (default `0.85`),
   the sample is rejected as a near-duplicate. Otherwise it is added to the index and written.

```
New sample → Embed → FAISS nearest-neighbor search
                              │
                    similarity ≥ threshold?
                       │               │
                      YES              NO
                       │               │
                    Discard         Accept + add to index
```

Semantic dedup runs *after* hash dedup. Hash check is O(1) and filters exact matches for free.
Semantic check only runs on samples that pass the hash filter.

---

## Benefits Over Hash-Only Dedup

| | Hash Dedup | Hash + Semantic Dedup |
|--|--|--|
| Catches exact duplicates | ✅ | ✅ |
| Catches paraphrases | ✗ | ✅ |
| Catches synonym rewrites | ✗ | ✅ |
| Catches word-order variants | ✗ | ✅ |
| Cost per sample | O(1), free | O(d) embedding + O(log n) search |
| Memory overhead | ~32 bytes/hash | ~24 bytes/vector (MiniLM) |
| Requires model download | No | Yes (~80 MB, cached after first use) |

The practical result is a dataset where every sample contributes *new* information,
which translates to better generalization and less overfitting during fine-tuning.

---

## Enabling Semantic Dedup

Add `--semantic-dedup` to any existing command:

```bash
# Classification
uv run python main.py classify \
  --name "sentiment" \
  --labels "positive,negative,neutral" \
  --total 1000 \
  --semantic-dedup \
  --output data/sentiment.jsonl

# Tool calling
uv run python main.py tool-call \
  --name "assistant" \
  --tools tools.json \
  --total 500 \
  --semantic-dedup \
  --output data/tool_calls.jsonl
```

That is the only change required. Everything else (batching, validation, resume) works identically.

---

## Configuration Options

| Option | Default | Description |
|--------|---------|-------------|
| `--semantic-dedup` | off | Enable semantic deduplication |
| `--similarity-threshold` | `0.85` | Cosine similarity cutoff (0–1) |
| `--embedding-model` | `all-MiniLM-L6-v2` | Sentence transformer model to use |

---

## Tuning the Threshold

The threshold controls how aggressive the deduplication is.

| Threshold | Effect |
|-----------|--------|
| `0.95+` | Only near-exact matches are rejected. Very permissive. |
| `0.85` | Paraphrases and synonym rewrites are rejected. **Recommended default.** |
| `0.75` | Topically similar sentences are rejected. High diversity, lower volume efficiency. |
| `< 0.70` | Very aggressive — may reject genuinely different samples on the same topic. |

```bash
# More permissive — let more variation through
uv run python main.py classify ... --semantic-dedup --similarity-threshold 0.92

# More aggressive — maximize topic diversity
uv run python main.py classify ... --semantic-dedup --similarity-threshold 0.78
```

---

## Model Choices

The default model (`all-MiniLM-L6-v2`) is the best starting point for most use cases:
fast, ~80 MB, and strong general-purpose semantic similarity.

| Model | Size | Speed | Best for |
|-------|------|-------|----------|
| `all-MiniLM-L6-v2` | 80 MB | Fast | General purpose — **recommended** |
| `all-mpnet-base-v2` | 420 MB | Moderate | Higher accuracy, larger datasets |
| `paraphrase-MiniLM-L3-v2` | 60 MB | Very fast | Speed-critical, lower accuracy |

```bash
uv run python main.py classify ... --semantic-dedup --embedding-model all-mpnet-base-v2
```

Models are downloaded once from HuggingFace and cached locally. No internet required after first use.

---

## Resume Support

Semantic dedup fully supports resume. On startup, the generator re-encodes all existing
samples from the output file and loads them into the FAISS index before generating new ones.
This ensures no near-duplicates of existing samples are introduced when continuing a run.

```bash
# First run — generates 300 samples, then stops
uv run python main.py classify --name "x" --labels "a,b" --total 500 --semantic-dedup --output data/x.jsonl

# Resume — picks up at 300, respects existing semantic index
uv run python main.py classify --name "x" --labels "a,b" --total 500 --semantic-dedup --output data/x.jsonl
```

---

## Performance Notes

- **First run startup:** loading and encoding existing samples from a large file takes time.
  A 10,000 sample file takes roughly 10–30 seconds to encode depending on hardware.
- **Per-sample cost:** each new sample requires one embedding call. At batch size 10,
  this is 10 embedding calls per LLM call — negligible compared to Ollama latency.
- **Memory:** FAISS stores vectors in RAM. Each MiniLM vector is 384 float32 values = ~1.5 KB.
  1 million samples ≈ 1.5 GB RAM. For most dataset sizes (< 100K samples) this is not a concern.
- **GPU:** if CUDA is available, sentence-transformers will use it automatically for encoding.
  FAISS runs on CPU by default; replace `faiss-cpu` with `faiss-gpu` in `pyproject.toml` for GPU search.

---

## When to Use Semantic Dedup

**Use it when:**
- Generating > 1,000 samples on a narrow topic (high paraphrase risk)
- Dataset quality is the priority over generation speed
- Fine-tuning for tasks where diversity directly affects performance (e.g. intent detection, SFT)

**Skip it when:**
- Generating small datasets (< 500 samples) — hash dedup is sufficient
- Speed is critical and near-duplicates are acceptable
- Inputs are naturally highly diverse (e.g. long-form instruction following)

---

## Roadmap

- [x] Phase 1 — Classification datasets
- [x] Phase 2 — Tool calling / MCP datasets
- [x] Phase 5.1 — Embedding-based semantic deduplication
- [ ] Phase 3 — Instruction-following / SFT datasets
- [ ] Phase 4 — RLHF preference datasets
- [ ] Phase 5.2 — Coverage tracker and curriculum generation
- [ ] Claude API backend
