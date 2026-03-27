import hashlib
import json
from collections.abc import Callable
from pathlib import Path


class HashIndex:
    def __init__(self, key_fn: Callable[[dict], str] | None = None):
        self._seen: set[str] = set()
        self._key_fn = key_fn

    def load_from_file(self, file_path: str) -> int:
        """Load existing hashes from a JSONL file for resume support. Returns count loaded."""
        p = Path(file_path)
        if not p.exists():
            return 0
        count = 0
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    sample = json.loads(line)
                    self.add(sample)
                    count += 1
                except (json.JSONDecodeError, KeyError):
                    pass
        return count

    def is_duplicate(self, sample: dict) -> bool:
        return self._compute_hash(sample) in self._seen

    def add(self, sample: dict) -> None:
        self._seen.add(self._compute_hash(sample))

    def _compute_hash(self, sample: dict) -> str:
        if self._key_fn is not None:
            normalized = self._key_fn(sample)
        else:
            normalized = sample["input"].strip().lower() + "|" + sample["label"].strip().lower()
        return hashlib.sha256(normalized.encode()).hexdigest()
