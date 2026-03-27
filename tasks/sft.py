from dataclasses import dataclass, field


@dataclass
class SFTExample:
    instruction: str
    response: str


@dataclass
class SFTTaskSpec:
    name: str
    topic: str
    batch_size: int = 5
    total_samples: int = 100
    type: str = "sft"
    description: str = ""
    examples: list[SFTExample] = field(default_factory=list)  # up to 2 few-shot examples
    min_response_len: int = 50
    max_response_len: int = 500
    constraints: list[str] = field(default_factory=lambda: [
        "instruction must be clear and specific",
        "response must directly and completely address the instruction",
        "vary instruction styles: questions, commands, requests",
    ])


@dataclass
class SFTSample:
    instruction: str
    response: str
