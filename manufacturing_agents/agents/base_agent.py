"""Base agent class with the agentic loop pattern.

All specialist agents inherit from this class. The loop:
1. Send message to Claude with tools
2. If Claude wants to use a tool → execute it, feed result back
3. If Claude is done → return final text
"""

import json
import time
import logging
from typing import Any, Callable

import anthropic

from manufacturing_agents.config import MAX_TOKENS

logger = logging.getLogger(__name__)


class BaseAgent:
    """Base class for all agents in the system.

    Each agent has:
    - A name for identification and logging
    - A system prompt defining its persona and expertise
    - A list of tool definitions (JSON schema for Claude)
    - A dict of tool handlers (name -> callable)
    - A model to use for API calls
    """

    def __init__(
        self,
        name: str,
        system_prompt: str,
        tools: list[dict],
        tool_handlers: dict[str, Callable],
        model: str = "claude-sonnet-4-20250514",
    ):
        self.name = name
        self.client = anthropic.Anthropic()
        self.system_prompt = system_prompt
        self.tools = tools
        self.tool_handlers = tool_handlers
        self.model = model

        # Metrics tracking
        self.api_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tool_call_count = 0
        self.start_time: float | None = None
        self.end_time: float | None = None

    def run(self, user_message: str, context: dict[str, Any] | None = None) -> str:
        """Run the agent with a user message and optional context.

        Args:
            user_message: The task or question for this agent.
            context: Optional structured data (e.g., results from previous agents).

        Returns:
            The agent's final text response.
        """
        self.start_time = time.time()
        self._reset_metrics()

        # Build the initial user message with context
        content = user_message
        if context:
            context_str = json.dumps(context, indent=2, default=str)
            content = f"Context data:\n```json\n{context_str}\n```\n\nTask:\n{user_message}"

        messages: list[dict] = [{"role": "user", "content": content}]

        while True:
            logger.info(f"[{self.name}] API call #{self.api_calls + 1}")

            response = self.client.messages.create(
                model=self.model,
                max_tokens=MAX_TOKENS,
                system=self.system_prompt,
                tools=self.tools,
                messages=messages,
            )

            self.api_calls += 1
            self.input_tokens += response.usage.input_tokens
            self.output_tokens += response.usage.output_tokens

            if response.stop_reason == "tool_use":
                # Process tool calls
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        self.tool_call_count += 1
                        logger.info(
                            f"[{self.name}] Tool call: {block.name}({json.dumps(block.input, default=str)[:200]})"
                        )

                        handler = self.tool_handlers.get(block.name)
                        if handler is None:
                            result = {"error": f"Unknown tool: {block.name}"}
                        else:
                            try:
                                result = handler(**block.input)
                            except Exception as e:
                                logger.error(f"[{self.name}] Tool error: {e}")
                                result = {"error": str(e)}

                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": json.dumps(result, default=str),
                        })

                messages.append({"role": "assistant", "content": [b.model_dump() for b in response.content]})
                messages.append({"role": "user", "content": tool_results})

            else:
                # end_turn — extract final text response
                self.end_time = time.time()
                final_text = "".join(
                    block.text for block in response.content if hasattr(block, "text")
                )
                logger.info(
                    f"[{self.name}] Done. API calls: {self.api_calls}, "
                    f"Tool calls: {self.tool_call_count}, "
                    f"Tokens: {self.input_tokens + self.output_tokens}"
                )
                return final_text

    def get_metrics(self) -> dict[str, Any]:
        """Return metrics for this agent's execution."""
        return {
            "agent_name": self.name,
            "api_calls": self.api_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "tool_calls": self.tool_call_count,
            "execution_time_seconds": (
                (self.end_time - self.start_time)
                if self.start_time and self.end_time
                else 0.0
            ),
        }

    def _reset_metrics(self):
        self.api_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tool_call_count = 0
        self.end_time = None
