from tasks.sft import SFTTaskSpec


def validate_sft(sample: dict, spec: SFTTaskSpec) -> bool:
    if not isinstance(sample, dict):
        return False

    if "instruction" not in sample or "response" not in sample:
        return False

    instruction = sample["instruction"]
    response = sample["response"]

    if not isinstance(instruction, str) or not instruction.strip():
        return False

    if not isinstance(response, str) or not response.strip():
        return False

    resp_len = len(response.strip())
    if resp_len < spec.min_response_len or resp_len > spec.max_response_len:
        return False

    return True
