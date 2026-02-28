"""Anthropic API client with forced tool_use and exponential backoff retry."""
import time
import logging
from typing import Any

import anthropic

logger = logging.getLogger(__name__)

MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 8096
MAX_RETRIES = 4
BASE_DELAY = 1.0  # seconds


class AnthropicClient:
    def __init__(self, api_key: str | None = None):
        self._client = anthropic.Anthropic(api_key=api_key)

    def call_with_tool(
        self,
        tool_name: str,
        tool_definition: dict,
        system_prompt: str,
        user_message: str,
        max_tokens: int = MAX_TOKENS,
    ) -> dict[str, Any]:
        """
        Call the Claude API forcing the specified tool and return its input dict.
        Retries with exponential backoff on rate-limit / server errors.
        """
        for attempt in range(MAX_RETRIES):
            try:
                response = self._client.messages.create(
                    model=MODEL,
                    max_tokens=max_tokens,
                    system=system_prompt,
                    tools=[tool_definition],
                    tool_choice={"type": "tool", "name": tool_name},
                    messages=[{"role": "user", "content": user_message}],
                )
                # Extract the tool_use block
                for block in response.content:
                    if block.type == "tool_use" and block.name == tool_name:
                        return block.input
                raise ValueError(
                    f"No tool_use block named '{tool_name}' found in response"
                )
            except anthropic.RateLimitError as e:
                delay = BASE_DELAY * (2 ** attempt)
                logger.warning("Rate limit hit (attempt %d/%d). Waiting %.1fs…", attempt + 1, MAX_RETRIES, delay)
                time.sleep(delay)
            except anthropic.APIStatusError as e:
                if e.status_code >= 500:
                    delay = BASE_DELAY * (2 ** attempt)
                    logger.warning("Server error %d (attempt %d/%d). Waiting %.1fs…", e.status_code, attempt + 1, MAX_RETRIES, delay)
                    time.sleep(delay)
                else:
                    raise
        raise RuntimeError(f"Failed after {MAX_RETRIES} attempts for tool '{tool_name}'")
