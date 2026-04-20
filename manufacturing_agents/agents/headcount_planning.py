"""Headcount Planning Agent.

Calculates staffing needs using takt time, cycle time analysis,
line balance efficiency, and OEE.
"""

import os

from manufacturing_agents.agents.base_agent import BaseAgent
from manufacturing_agents.config import HEADCOUNT_MODEL
from manufacturing_agents.tools.headcount_tools import (
    HEADCOUNT_TOOL_DEFINITIONS,
    HEADCOUNT_TOOL_HANDLERS,
)

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "headcount.txt")


class HeadcountPlanningAgent(BaseAgent):
    def __init__(self, model: str | None = None):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            system_prompt = f.read()

        super().__init__(
            name="headcount_planning",
            system_prompt=system_prompt,
            tools=HEADCOUNT_TOOL_DEFINITIONS,
            tool_handlers=HEADCOUNT_TOOL_HANDLERS,
            model=model or HEADCOUNT_MODEL,
        )

    def analyze(self, line_config: dict, buffer_results: dict | None = None) -> str:
        """Run headcount planning analysis.

        Args:
            line_config: ManufacturingLineInput as dict.
            buffer_results: Optional BufferSizingOutput as dict.

        Returns:
            Agent's analysis as text with structured results.
        """
        context = {"line_config": line_config}
        if buffer_results:
            context["buffer_results"] = buffer_results

        task = (
            "Analyze the manufacturing line staffing needs. Calculate:\n"
            "1. Takt time: target_throughput is PARTS PER HOUR. "
            "Call calculate_takt_time(demand_per_day=target_throughput × shift_hours, "
            "available_time_seconds=shift_hours × 3600). "
            "Example: 24 parts/hr × 8 hr = 192 parts/shift, takt = 28800/192 = 150 s/part.\n"
            "2. OEE for each station (use MTBF/MTTR for availability if provided, else assume 0.95)\n"
            "3. Target cycle time for each station\n"
            "4. Cycle time analysis (effective CT = processing_time / num_machines)\n"
            "5. Operators needed per station (cap at operators_per_machine × num_machines for machine-paced stations)\n"
            "6. Line balance efficiency\n"
            "7. Overall line OEE\n"
            "8. Report both machine utilization (ρ = arrival_rate/service_rate) AND operator utilization (CT/takt)"
        )
        return self.run(task, context=context)
