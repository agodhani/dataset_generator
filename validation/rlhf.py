from tasks.rlhf import RLHFTaskSpec


def validate_rlhf(sample: dict, spec: RLHFTaskSpec) -> bool:
    if not isinstance(sample, dict):
        return False

    if not all(k in sample for k in ("prompt", "chosen", "rejected")):
        return False

    for field in ("prompt", "chosen", "rejected"):
        if not isinstance(sample[field], str) or not sample[field].strip():
            return False

    # Chosen and rejected must actually differ
    if sample["chosen"].strip() == sample["rejected"].strip():
        return False

    chosen_len = len(sample["chosen"].strip())
    rejected_len = len(sample["rejected"].strip())

    if chosen_len < spec.min_response_len or rejected_len < spec.min_response_len:
        return False

    if chosen_len > spec.max_response_len or rejected_len > spec.max_response_len:
        return False

    return True
