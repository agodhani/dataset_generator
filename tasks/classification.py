from dataclasses import dataclass, field


@dataclass
class TaskSpec:
    name: str
    type: str
    labels: list[str]
    batch_size: int
    total_samples: int
    description: str = ""
    constraints: list[str] = field(default_factory=lambda: [
        "diverse phrasing",
        "realistic inputs",
        "balanced labels across all provided labels",
    ])


@dataclass
class ClassificationSample:
    input: str
    label: str
