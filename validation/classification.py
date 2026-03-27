def validate(sample: dict, labels: list[str]) -> bool:
    return (
        isinstance(sample, dict)
        and "input" in sample
        and "label" in sample
        and isinstance(sample["input"], str)
        and isinstance(sample["label"], str)
        and sample["label"] in labels
        and bool(sample["input"].strip())
    )
