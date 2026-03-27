import json

from tasks.classification import TaskSpec
from tasks.rlhf import RLHFTaskSpec
from tasks.sft import SFTTaskSpec
from tasks.tool_calling import MCPTaskSpec


def compile_classification_prompt(spec: TaskSpec, batch_count: int) -> str:
    labels_str = "\n".join(f"- {label}" for label in spec.labels)
    constraints_str = "\n".join(f"- {c}" for c in spec.constraints)

    context_line = f"\nCONTEXT: {spec.description}" if spec.description else ""

    return (
        f"TASK: classification{context_line}\n"
        f"COUNT: {batch_count}\n"
        f"\nLABELS:\n{labels_str}\n"
        f"\nCONSTRAINTS:\n{constraints_str}\n"
        f"\nOUTPUT: JSON array only — no extra text.\n"
        f'Example: [{{"input": "...", "label": "..."}}]'
    )


def compile_tool_calling_prompt(spec: MCPTaskSpec, batch_count: int) -> str:
    tools_str = "\n".join(
        f"{t.name}({', '.join(f'{k}:{v}' for k, v in t.parameters.items())})"
        + (f" — {t.description}" if t.description else "")
        for t in spec.tools
    )
    constraints_str = "\n".join(f"- {c}" for c in spec.constraints)
    context_line = f"\nCONTEXT: {spec.description}" if spec.description else ""

    first_tool = spec.tools[0]
    example_args = {k: f"<{v}>" for k, v in first_tool.parameters.items()}
    example = json.dumps(
        {"user_input": "...", "tool_name": first_tool.name, "arguments": example_args}
    )

    return (
        f"TASK: tool_calling{context_line}\n"
        f"COUNT: {batch_count}\n"
        f"\nTOOLS:\n{tools_str}\n"
        f"\nCONSTRAINTS:\n{constraints_str}\n"
        f"\nOUTPUT: JSON array only — no extra text.\n"
        f"Example: [{example}]"
    )


def compile_sft_prompt(spec: SFTTaskSpec, batch_count: int) -> str:
    context_line = f"\nCONTEXT: {spec.description}" if spec.description else ""
    max_tokens_hint = max(10, spec.max_response_len // 4)
    constraints_str = "\n".join(f"- {c}" for c in spec.constraints)

    examples_section = ""
    if spec.examples:
        parts = [
            f"Instruction: {ex.instruction}\nResponse: {ex.response}"
            for ex in spec.examples[:2]
        ]
        examples_section = "\nEXAMPLES:\n" + "\n\n".join(parts) + "\n"

    return (
        f"TASK: instruction_following\n"
        f"TOPIC: {spec.topic}{context_line}\n"
        f"COUNT: {batch_count}\n"
        f"MAX_RESPONSE_TOKENS: {max_tokens_hint}\n"
        f"{examples_section}"
        f"\nCONSTRAINTS:\n{constraints_str}\n"
        f"\nOUTPUT: JSON array only — no extra text.\n"
        f'Example: [{{"instruction": "...", "response": "..."}}]'
    )


def compile_rlhf_prompt_generator(spec: RLHFTaskSpec, batch_count: int) -> str:
    context_line = f"\nCONTEXT: {spec.description}" if spec.description else ""
    constraints_str = "\n".join(f"- {c}" for c in spec.constraints)
    return (
        f"TASK: generate_prompts\n"
        f"TOPIC: {spec.topic}{context_line}\n"
        f"COUNT: {batch_count}\n"
        f"\nCONSTRAINTS:\n{constraints_str}\n"
        f"\nOUTPUT: JSON array of strings — no extra text.\n"
        f'Example: ["...", "..."]'
    )


def compile_rlhf_response_generator(prompts: list[str], spec: RLHFTaskSpec) -> str:
    max_tokens_hint = max(10, spec.max_response_len // 4)
    numbered = "\n".join(f"{i + 1}. {p}" for i, p in enumerate(prompts))
    return (
        f"TASK: generate_responses\n"
        f"COUNT: {len(prompts)}\n"
        f"MAX_RESPONSE_TOKENS: {max_tokens_hint}\n"
        f"\nWrite a direct, high-quality response to each prompt below.\n"
        f"\nPROMPTS:\n{numbered}\n"
        f"\nOUTPUT: JSON array of strings (one response per prompt, same order) — no extra text.\n"
        f'Example: ["response_1", "response_2"]'
    )


def compile_rlhf_judge(triples: list[tuple[str, str, str]], spec: RLHFTaskSpec) -> str:
    items = []
    for i, (prompt, a, b) in enumerate(triples):
        items.append(f"{i + 1}. Prompt: {prompt}\n   A: {a}\n   B: {b}")
    items_str = "\n\n".join(items)
    return (
        f"TASK: judge_responses\n"
        f"COUNT: {len(triples)}\n"
        f"\nFor each item choose the response that is more helpful, accurate, and well-written.\n"
        f"\nITEMS:\n{items_str}\n"
        f'\nOUTPUT: JSON array of "A" or "B" (one per item, same order) — no extra text.\n'
        f'Example: ["A", "B"]'
    )
