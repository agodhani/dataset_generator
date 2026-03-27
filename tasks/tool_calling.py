from dataclasses import dataclass, field


@dataclass
class ToolSpec:
    name: str
    parameters: dict[str, str]  # param_name -> type ("str", "int", "float", "bool")
    description: str = ""


@dataclass
class MCPTaskSpec:
    name: str
    tools: list[ToolSpec]
    batch_size: int = 5
    total_samples: int = 100
    type: str = "tool_calling"
    description: str = ""
    constraints: list[str] = field(default_factory=lambda: [
        "varied and realistic user phrasing",
        "use each tool roughly equally",
        "arguments must be plausible and internally consistent",
    ])


@dataclass
class ToolCallSample:
    user_input: str
    tool_name: str
    arguments: dict
