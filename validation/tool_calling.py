from tasks.tool_calling import MCPTaskSpec

_TYPE_MAP: dict[str, type] = {
    "str": str,
    "string": str,
    "int": int,
    "integer": int,
    "float": float,
    "number": float,
    "bool": bool,
    "boolean": bool,
}


def validate_tool_call(sample: dict, spec: MCPTaskSpec) -> bool:
    if not isinstance(sample, dict):
        return False

    if not all(k in sample for k in ("user_input", "tool_name", "arguments")):
        return False

    if not isinstance(sample["user_input"], str) or not sample["user_input"].strip():
        return False

    if not isinstance(sample["arguments"], dict):
        return False

    tool = next((t for t in spec.tools if t.name == sample["tool_name"]), None)
    if tool is None:
        return False

    for param_name, param_type in tool.parameters.items():
        if param_name not in sample["arguments"]:
            return False
        expected = _TYPE_MAP.get(param_type, str)
        if not isinstance(sample["arguments"][param_name], expected):
            return False

    return True
