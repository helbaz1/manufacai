"""Validation & Verification Agent.

Verifies all agent outputs through sanity checks and cross-validates
analytical results against simulation results.
"""

import os

from manufacturing_agents.agents.base_agent import BaseAgent
from manufacturing_agents.config import VALIDATION_MODEL
from manufacturing_agents.tools.validation_tools import (
    VALIDATION_TOOL_DEFINITIONS,
    VALIDATION_TOOL_HANDLERS,
)

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "validation.txt")


class ValidationAgent(BaseAgent):
    def __init__(self, model: str | None = None):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            system_prompt = f.read()

        super().__init__(
            name="validation",
            system_prompt=system_prompt,
            tools=VALIDATION_TOOL_DEFINITIONS,
            tool_handlers=VALIDATION_TOOL_HANDLERS,
            model=model or VALIDATION_MODEL,
        )

    def analyze(
        self,
        buffer_results: dict | None = None,
        headcount_results: dict | None = None,
        simulation_results: dict | None = None,
    ) -> str:
        """Validate and verify all agent results.

        Args:
            buffer_results: BufferSizingOutput as dict.
            headcount_results: HeadcountOutput as dict.
            simulation_results: SimulationOutput as dict.

        Returns:
            Validation report as text.
        """
        context = {}
        agents_to_verify = []

        if buffer_results:
            context["buffer_results"] = buffer_results
            agents_to_verify.append("buffer_sizing")
        if headcount_results:
            context["headcount_results"] = headcount_results
            agents_to_verify.append("headcount")
        if simulation_results:
            context["simulation_results"] = simulation_results
            agents_to_verify.append("simulation")

        task = (
            "Validate and verify the results from the following agents: "
            f"{', '.join(agents_to_verify)}.\n\n"
            "Step 1: Run verify_agent_output for each agent to sanity-check their outputs.\n"
            "Step 2: If both analytical (buffer/headcount) and simulation results are available, "
            "compare KPIs using compare_kpis. Compare:\n"
            "  - throughput (from buffer utilization analysis vs simulation)\n"
            "  - station utilizations (analytical rho vs simulated utilization)\n"
            "  - OEE (calculated vs simulated)\n"
            "Step 3: Check Little's Law using simulation throughput, WIP, and lead time.\n"
            "Step 4: Provide overall verdict, discrepancies, and recommendations."
        )
        return self.run(task, context=context)
