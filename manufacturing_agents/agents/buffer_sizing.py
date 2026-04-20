"""Buffer Sizing Agent.

Uses queueing theory (M/M/1, M/M/c, M/M/1/K) to calculate optimal
inter-station buffer sizes and identify bottlenecks.
"""

import os

from manufacturing_agents.agents.base_agent import BaseAgent
from manufacturing_agents.config import BUFFER_MODEL
from manufacturing_agents.tools.buffer_tools import (
    BUFFER_TOOL_DEFINITIONS,
    BUFFER_TOOL_HANDLERS,
)

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "buffer.txt")


class BufferSizingAgent(BaseAgent):
    def __init__(self, model: str | None = None):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            system_prompt = f.read()

        super().__init__(
            name="buffer_sizing",
            system_prompt=system_prompt,
            tools=BUFFER_TOOL_DEFINITIONS,
            tool_handlers=BUFFER_TOOL_HANDLERS,
            model=model or BUFFER_MODEL,
        )

    def analyze(self, line_config: dict) -> str:
        """Run buffer sizing analysis on a manufacturing line.

        Args:
            line_config: ManufacturingLineInput as dict.

        Returns:
            Agent's analysis as text with structured results.
        """
        task = (
            "Analyze the following manufacturing line and determine optimal "
            "buffer sizes between each pair of adjacent stations. Also identify "
            "the bottleneck station.\n\n"
            "For each station, calculate the service rate (μ = 3600 / processing_time_mean), "
            "then use the appropriate queueing model based on the number of machines. "
            "Use M/M/1/K to find the minimum buffer size with blocking probability ≤ 1%."
        )
        return self.run(task, context=line_config)
