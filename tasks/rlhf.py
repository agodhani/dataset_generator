from dataclasses import dataclass, field


@dataclass
class RLHFTaskSpec:
    name: str
    topic: str
    batch_size: int = 3  # prompts generated per pipeline round
    total_samples: int = 100
    type: str = "rlhf"
    description: str = ""
    min_response_len: int = 50
    max_response_len: int = 400
    constraints: list[str] = field(default_factory=lambda: [
        "prompts should be open-ended with room for meaningfully different responses",
        "responses should be distinguishable in quality, depth, or accuracy",
    ])


@dataclass
class RLHFSample:
    prompt: str
    chosen: str
    rejected: str
