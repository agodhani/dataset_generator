import json
from pathlib import Path


class JsonlWriter:
    def __init__(self, file_path: str):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)

    def append_batch(self, samples: list[dict]) -> None:
        with open(self.file_path, "a") as f:
            for s in samples:
                f.write(json.dumps(s) + "\n")
