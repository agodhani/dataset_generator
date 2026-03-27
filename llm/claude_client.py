from .base import LLMClient


class ClaudeClient(LLMClient):
    """Stub — not yet implemented. Will use the Anthropic SDK."""

    def __init__(self, api_key: str, model: str = "claude-sonnet-4-6"):
        self.api_key = api_key
        self.model = model

    async def generate(self, prompt: str) -> str:
        raise NotImplementedError(
            "ClaudeClient is not yet implemented. "
            "Install anthropic and wire up the SDK here."
        )
