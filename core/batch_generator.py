import json
from llm.base import LLMClient


async def generate_batch(llm: LLMClient, prompt: str) -> list[dict]:
    raw = await llm.generate(prompt)

    # Find the outermost JSON array in the response, ignoring surrounding text
    start = raw.find("[")
    end = raw.rfind("]")
    if start == -1 or end == -1 or end <= start:
        return []

    try:
        result = json.loads(raw[start : end + 1])
        return result if isinstance(result, list) else []
    except json.JSONDecodeError:
        return []
