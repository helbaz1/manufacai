"""Simulation Agent.

Runs SimPy discrete event simulations to model the manufacturing line
and validate analytical results from other agents.
"""

import os

from manufacturing_agents.agents.base_agent import BaseAgent
from manufacturing_agents.config import (
    SIMULATION_MODEL,
    DEFAULT_SIM_DURATION_HOURS,
    DEFAULT_WARMUP_HOURS,
    DEFAULT_NUM_REPLICATIONS,
    DEFAULT_RANDOM_SEED,
)
from manufacturing_agents.tools.simulation_tools import (
    SIMULATION_TOOL_DEFINITIONS,
    SIMULATION_TOOL_HANDLERS,
)

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "simulation.txt")


class SimulationAgent(BaseAgent):
    def __init__(self, model: str | None = None):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            system_prompt = f.read()

        super().__init__(
            name="simulation",
            system_prompt=system_prompt,
            tools=SIMULATION_TOOL_DEFINITIONS,
            tool_handlers=SIMULATION_TOOL_HANDLERS,
            model=model or SIMULATION_MODEL,
        )

    def analyze(
        self,
        line_config: dict,
        buffer_results: dict | None = None,
        headcount_results: dict | None = None,
    ) -> str:
        """Run simulation of the manufacturing line.

        Args:
            line_config: ManufacturingLineInput as dict.
            buffer_results: Optional BufferSizingOutput as dict.
            headcount_results: Optional HeadcountOutput as dict.

        Returns:
            Agent's analysis as text with simulation KPIs.
        """
        context = {"line_config": line_config}
        if buffer_results:
            context["buffer_results"] = buffer_results
        if headcount_results:
            context["headcount_results"] = headcount_results

        # Build buffer sizes from buffer results or use defaults
        buffer_sizes_info = ""
        if buffer_results and "buffers" in buffer_results:
            buffers = buffer_results["buffers"]
            buffer_sizes_info = "\n".join(
                f"- {b['buffer_id']}: {b['recommended_size']}" for b in buffers
            )
            buffer_sizes_info = f"\n\nUse these buffer sizes:\n{buffer_sizes_info}"

        task = (
            "Run a discrete event simulation of the manufacturing line. "
            f"Use {DEFAULT_NUM_REPLICATIONS} replications, "
            f"{DEFAULT_SIM_DURATION_HOURS}h duration, "
            f"{DEFAULT_WARMUP_HOURS}h warmup, seed {DEFAULT_RANDOM_SEED}.\n\n"
            "Configure the simulation with:\n"
            "- Station processing times and number of machines from the line config\n"
            "- MTBF/MTTR for breakdowns if provided\n"
            "- Quality rates from the line config\n"
            "- Arrival rate from the line config\n"
            f"{buffer_sizes_info}\n\n"
            "Report: throughput, lead time, WIP, station utilizations, "
            "buffer levels, OEE, bottleneck, and confidence intervals."
        )
        return self.run(task, context=context)
