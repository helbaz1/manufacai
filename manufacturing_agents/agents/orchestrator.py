"""Orchestrator Agent.

Coordinates specialist agents to solve manufacturing line design problems.
Implements smart delegation — only invokes agents that are needed.
"""

import json
import os
import time
import logging
from typing import Any

from manufacturing_agents.agents.base_agent import BaseAgent
from manufacturing_agents.agents.buffer_sizing import BufferSizingAgent
from manufacturing_agents.agents.headcount_planning import HeadcountPlanningAgent
from manufacturing_agents.agents.simulation import SimulationAgent
from manufacturing_agents.agents.validation import ValidationAgent
from manufacturing_agents.config import (
    ORCHESTRATOR_MODEL,
    MAX_VALIDATION_RETRIES,
)

logger = logging.getLogger(__name__)

PROMPT_PATH = os.path.join(os.path.dirname(__file__), "..", "prompts", "orchestrator.txt")


def _determine_required_agents(user_request: str) -> dict:
    """Classify which agents are needed based on the user's request.

    Args:
        user_request: The natural language request from the user.

    Returns:
        dict with boolean flags for each agent and workflow description.
    """
    request_lower = user_request.lower()

    # Keywords for each agent
    # Expanded keyword sets to improve semantic routing coverage.
    # NL-5 testing revealed that common manufacturing consulting language
    # (e.g., 'problem', 'optimize') was not triggering full pipeline.
    buffer_keywords = ["buffer", "queue", "blocking", "wip", "work-in-process", "inventory"]
    headcount_keywords = [
        "headcount", "operator", "staffing", "takt", "oee", "balance", "workforce",
        "worker", "labor", "employee", "manpower", "personnel", "efficiency",
    ]
    simulation_keywords = [
        "simulat", "simpy", "validate", "verify", "model",
        "bottleneck", "throughput", "lead time", "capacity", "performance",
    ]
    full_keywords = [
        "design", "full", "complete", "all", "entire", "overall", "comprehensive",
        "optimize", "problem", "trouble", "issue", "analyze", "analysis",
        "help", "recommend", "recommendation", "improve", "improvement",
        "assess", "assessment", "evaluate", "evaluation", "review",
    ]

    need_full = any(kw in request_lower for kw in full_keywords)

    need_buffer = need_full or any(kw in request_lower for kw in buffer_keywords)
    need_headcount = need_full or any(kw in request_lower for kw in headcount_keywords)
    need_simulation = need_full or any(kw in request_lower for kw in simulation_keywords)
    need_validation = need_simulation  # Validation runs whenever simulation runs

    # If nothing specific matched, run full pipeline
    if not any([need_buffer, need_headcount, need_simulation]):
        need_buffer = True
        need_headcount = True
        need_simulation = True
        need_validation = True

    agents = []
    if need_buffer:
        agents.append("buffer_sizing")
    if need_headcount:
        agents.append("headcount_planning")
    if need_simulation:
        agents.append("simulation")
    if need_validation:
        agents.append("validation")

    return {
        "need_buffer": need_buffer,
        "need_headcount": need_headcount,
        "need_simulation": need_simulation,
        "need_validation": need_validation,
        "agents_to_run": agents,
        "description": f"Will run: {', '.join(agents)}",
    }


def _delegate_to_buffer_agent(line_config_json: str) -> dict:
    """Delegate to the Buffer Sizing Agent.

    Args:
        line_config_json: ManufacturingLineInput as JSON string.

    Returns:
        dict with agent response and metrics.
    """
    agent = BufferSizingAgent()
    line_config = json.loads(line_config_json)
    response = agent.analyze(line_config)
    return {
        "response": response,
        "metrics": agent.get_metrics(),
    }


def _delegate_to_headcount_agent(
    line_config_json: str, buffer_results_json: str = ""
) -> dict:
    """Delegate to the Headcount Planning Agent.

    Args:
        line_config_json: ManufacturingLineInput as JSON string.
        buffer_results_json: Optional BufferSizingOutput as JSON string.

    Returns:
        dict with agent response and metrics.
    """
    agent = HeadcountPlanningAgent()
    line_config = json.loads(line_config_json)
    buffer_results = json.loads(buffer_results_json) if buffer_results_json else None
    response = agent.analyze(line_config, buffer_results)
    return {
        "response": response,
        "metrics": agent.get_metrics(),
    }


def _delegate_to_simulation_agent(
    line_config_json: str,
    buffer_results_json: str = "",
    headcount_results_json: str = "",
) -> dict:
    """Delegate to the Simulation Agent.

    Args:
        line_config_json: ManufacturingLineInput as JSON string.
        buffer_results_json: Optional BufferSizingOutput as JSON string.
        headcount_results_json: Optional HeadcountOutput as JSON string.

    Returns:
        dict with agent response and metrics.
    """
    agent = SimulationAgent()
    line_config = json.loads(line_config_json)
    buffer_results = json.loads(buffer_results_json) if buffer_results_json else None
    headcount_results = json.loads(headcount_results_json) if headcount_results_json else None
    response = agent.analyze(line_config, buffer_results, headcount_results)
    return {
        "response": response,
        "metrics": agent.get_metrics(),
    }


def _delegate_to_validation_agent(
    buffer_results_json: str = "",
    headcount_results_json: str = "",
    simulation_results_json: str = "",
) -> dict:
    """Delegate to the Validation & Verification Agent.

    Args:
        buffer_results_json: Optional BufferSizingOutput as JSON string.
        headcount_results_json: Optional HeadcountOutput as JSON string.
        simulation_results_json: Optional SimulationOutput as JSON string.

    Returns:
        dict with agent response and metrics.
    """
    agent = ValidationAgent()
    buffer_results = json.loads(buffer_results_json) if buffer_results_json else None
    headcount_results = json.loads(headcount_results_json) if headcount_results_json else None
    simulation_results = json.loads(simulation_results_json) if simulation_results_json else None
    response = agent.analyze(buffer_results, headcount_results, simulation_results)
    return {
        "response": response,
        "metrics": agent.get_metrics(),
    }


# Tool definitions for the orchestrator
ORCHESTRATOR_TOOL_DEFINITIONS = [
    {
        "name": "determine_required_agents",
        "description": (
            "Analyze the user's request and determine which specialist agents need to run. "
            "Returns which agents are needed based on keywords in the request."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "user_request": {
                    "type": "string",
                    "description": "The user's natural language request",
                },
            },
            "required": ["user_request"],
        },
    },
    {
        "name": "delegate_to_buffer_agent",
        "description": (
            "Delegate buffer sizing analysis to the Buffer Sizing Agent. "
            "This agent calculates optimal buffer sizes using queueing theory "
            "and identifies bottlenecks. Pass the full manufacturing line config as JSON."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "line_config_json": {
                    "type": "string",
                    "description": "ManufacturingLineInput as JSON string",
                },
            },
            "required": ["line_config_json"],
        },
    },
    {
        "name": "delegate_to_headcount_agent",
        "description": (
            "Delegate headcount planning to the Headcount Planning Agent. "
            "Calculates takt time, operators needed, OEE, and line balance. "
            "Optionally include buffer results for context."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "line_config_json": {
                    "type": "string",
                    "description": "ManufacturingLineInput as JSON string",
                },
                "buffer_results_json": {
                    "type": "string",
                    "description": "Optional BufferSizingOutput as JSON string",
                },
            },
            "required": ["line_config_json"],
        },
    },
    {
        "name": "delegate_to_simulation_agent",
        "description": (
            "Delegate simulation to the Simulation Agent. "
            "Runs SimPy discrete event simulation of the manufacturing line. "
            "Include buffer sizes and headcount for accurate modeling."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "line_config_json": {
                    "type": "string",
                    "description": "ManufacturingLineInput as JSON string",
                },
                "buffer_results_json": {
                    "type": "string",
                    "description": "Optional BufferSizingOutput as JSON string",
                },
                "headcount_results_json": {
                    "type": "string",
                    "description": "Optional HeadcountOutput as JSON string",
                },
            },
            "required": ["line_config_json"],
        },
    },
    {
        "name": "delegate_to_validation_agent",
        "description": (
            "Delegate validation to the Validation Agent. "
            "Verifies all agent outputs and compares analytical vs simulation results. "
            "Pass all available results for comprehensive validation."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "buffer_results_json": {
                    "type": "string",
                    "description": "BufferSizingOutput as JSON string",
                },
                "headcount_results_json": {
                    "type": "string",
                    "description": "HeadcountOutput as JSON string",
                },
                "simulation_results_json": {
                    "type": "string",
                    "description": "SimulationOutput as JSON string",
                },
            },
            "required": [],
        },
    },
]

ORCHESTRATOR_TOOL_HANDLERS = {
    "determine_required_agents": lambda **kwargs: _determine_required_agents(**kwargs),
    "delegate_to_buffer_agent": lambda **kwargs: _delegate_to_buffer_agent(**kwargs),
    "delegate_to_headcount_agent": lambda **kwargs: _delegate_to_headcount_agent(**kwargs),
    "delegate_to_simulation_agent": lambda **kwargs: _delegate_to_simulation_agent(**kwargs),
    "delegate_to_validation_agent": lambda **kwargs: _delegate_to_validation_agent(**kwargs),
}


class OrchestratorAgent(BaseAgent):
    def __init__(self, model: str | None = None):
        with open(PROMPT_PATH, "r", encoding="utf-8") as f:
            system_prompt = f.read()

        super().__init__(
            name="orchestrator",
            system_prompt=system_prompt,
            tools=ORCHESTRATOR_TOOL_DEFINITIONS,
            tool_handlers=ORCHESTRATOR_TOOL_HANDLERS,
            model=model or ORCHESTRATOR_MODEL,
        )
        self.sub_agent_metrics: list[dict] = []

    def _wrap_delegation_handler(self, handler):
        """Wrap a delegation tool handler to capture sub-agent metrics."""
        def wrapped(**kwargs):
            result = handler(**kwargs)
            if isinstance(result, dict) and "metrics" in result:
                self.sub_agent_metrics.append(result["metrics"])
            return result
        return wrapped

    def run(self, user_message: str, context: dict[str, Any] | None = None) -> str:
        """Standard run — used when the orchestrator is called directly (not via orchestrate()).

        orchestrate() bypasses this method for synthesis and calls the Anthropic
        client directly (without tools) to prevent agents from being re-invoked.
        """
        return super().run(user_message, context)

    def get_metrics(self) -> dict:
        """Return aggregated metrics: orchestrator + all sub-agents."""
        orch_metrics = super().get_metrics()

        total_api_calls = orch_metrics["api_calls"]
        total_input_tokens = orch_metrics["input_tokens"]
        total_output_tokens = orch_metrics["output_tokens"]
        total_tool_calls = orch_metrics["tool_calls"]

        for m in self.sub_agent_metrics:
            total_api_calls += m.get("api_calls", 0)
            total_input_tokens += m.get("input_tokens", 0)
            total_output_tokens += m.get("output_tokens", 0)
            total_tool_calls += m.get("tool_calls", 0)

        return {
            **orch_metrics,
            "total_api_calls": total_api_calls,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_tool_calls": total_tool_calls,
            "total_tokens": total_input_tokens + total_output_tokens,
            "sub_agent_metrics": self.sub_agent_metrics,
            "num_sub_agents": len(self.sub_agent_metrics),
        }

    def _run_agents_programmatically(
        self, agents_to_run: list[str], line_config: dict
    ) -> dict:
        """Run required agents in order via Python — no LLM routing decisions.

        Each specialist agent receives the line_config and optional STRUCTURED results
        from upstream agents.  Agent text responses are kept separate from the
        structured dicts passed between agents to avoid type confusion.

        Returns:
            Dict with text responses keyed by agent name.
        """
        line_config_json = json.dumps(line_config, default=str)
        # Store text responses for synthesis
        results: dict[str, str] = {}

        if "buffer_sizing" in agents_to_run:
            r = _delegate_to_buffer_agent(line_config_json)
            results["buffer"] = r["response"]  # text
            if r.get("metrics"):
                self.sub_agent_metrics.append(r["metrics"])

        if "headcount_planning" in agents_to_run:
            # Pass empty string so headcount agent receives no buffer context
            # (agents are self-sufficient with line_config alone)
            r = _delegate_to_headcount_agent(line_config_json, "")
            results["headcount"] = r["response"]
            if r.get("metrics"):
                self.sub_agent_metrics.append(r["metrics"])

        if "simulation" in agents_to_run:
            # Do NOT forward text strings as buffer/headcount JSON —
            # SimulationAgent.analyze() expects a structured dict or None.
            r = _delegate_to_simulation_agent(line_config_json, "", "")
            results["simulation"] = r["response"]
            if r.get("metrics"):
                self.sub_agent_metrics.append(r["metrics"])

        if "validation" in agents_to_run:
            r = _delegate_to_validation_agent("", "", "")
            results["validation"] = r["response"]
            if r.get("metrics"):
                self.sub_agent_metrics.append(r["metrics"])

        return results

    def orchestrate(
        self,
        user_request: str,
        line_config: dict,
        pre_computed: dict | None = None,
    ) -> str:
        """Main entry point for the orchestrator.

        Routing is enforced programmatically via _determine_required_agents().
        Pre-computed data from Pipeline 1 (direct tool calls) is injected into the
        synthesis prompt so the text report is consistent with the charts.

        Args:
            user_request: Natural language request from the user.
            line_config: ManufacturingLineInput as dict.
            pre_computed: Optional dict with keys 'buffer_data' and/or 'sim_data'
                already computed by api.py. When provided, those agents are skipped
                and the pre-computed numbers are used directly in the synthesis.

        Returns:
            Final report as text.
        """
        self.sub_agent_metrics = []
        self.start_time = time.time()
        self._reset_metrics()   # reset api_calls / input_tokens / output_tokens counters

        # Step 1: Determine routing deterministically (keyword-based)
        routing = _determine_required_agents(user_request)
        agents_to_run = list(routing["agents_to_run"])
        logger.info("Routing decision: %s", agents_to_run)

        # Step 2: Skip agents whose results are already pre-computed (avoid duplication)
        if pre_computed:
            if pre_computed.get("buffer_data") and "buffer_sizing" in agents_to_run:
                agents_to_run.remove("buffer_sizing")
                logger.info("Skipping buffer_sizing agent — using pre-computed data")
            if pre_computed.get("sim_data") and "simulation" in agents_to_run:
                agents_to_run.remove("simulation")
                logger.info("Skipping simulation agent — using pre-computed data")
            if pre_computed.get("sim_data") and "validation" in agents_to_run:
                agents_to_run.remove("validation")
                logger.info("Skipping validation agent — pre-computed sim data used for validation")

        # Step 3: Run remaining agents programmatically (typically headcount)
        agent_results = self._run_agents_programmatically(agents_to_run, line_config)

        # Step 4: Compile result sections for synthesis.
        # Pre-computed data takes priority — these are the exact numbers shown in the charts.
        result_sections = []

        if pre_computed and pre_computed.get("buffer_data"):
            bd = pre_computed["buffer_data"]
            result_sections.append(
                "BUFFER SIZING RESULTS (queueing theory, M/M/1/K — these are the AUTHORITATIVE numbers):\n"
                + json.dumps({
                    "buffer_sizes": bd.get("buffer_sizes", {}),
                    "blocking_probabilities": bd.get("blocking_probs", {}),
                    "station_utilizations_analytical": bd.get("utilizations", {}),
                }, indent=2)
            )
        elif "buffer" in agent_results:
            result_sections.append(
                f"BUFFER SIZING RESULTS:\n{json.dumps(agent_results['buffer'], indent=2, default=str)}"
            )

        if "headcount" in agent_results:
            result_sections.append(
                f"HEADCOUNT PLANNING RESULTS:\n{json.dumps(agent_results['headcount'], indent=2, default=str)}"
            )

        if pre_computed and pre_computed.get("sim_data"):
            sd = pre_computed["sim_data"]
            station_names = {
                s["station_id"]: s.get("name", s["station_id"])
                for s in line_config.get("stations", [])
            }
            named_utils = {
                f"{sid} ({station_names.get(sid, sid)})": round(v * 100, 1)
                for sid, v in sd.get("station_utilizations", {}).items()
            }
            named_oee = {
                f"{sid} ({station_names.get(sid, sid)})": round(v * 100, 1)
                for sid, v in sd.get("station_oee", {}).items()
            }
            result_sections.append(
                "SIMULATION RESULTS (SimPy DES, 10 replications — these are the AUTHORITATIVE numbers):\n"
                + json.dumps({
                    "throughput_parts_per_hour": sd.get("throughput"),
                    "average_lead_time_hours": sd.get("average_lead_time"),
                    "average_wip_parts": sd.get("average_wip"),
                    "bottleneck_station": sd.get("bottleneck_station"),
                    "station_utilizations_percent": named_utils,
                    "station_oee_percent": named_oee,
                    "confidence_intervals": sd.get("confidence_intervals", {}),
                }, indent=2)
            )
        elif "simulation" in agent_results:
            result_sections.append(
                f"SIMULATION RESULTS:\n{json.dumps(agent_results['simulation'], indent=2, default=str)}"
            )

        if "validation" in agent_results:
            result_sections.append(
                f"VALIDATION RESULTS:\n{json.dumps(agent_results['validation'], indent=2, default=str)}"
            )

        # Step 5: LLM synthesizes a final report — tools are disabled so the LLM
        # cannot re-invoke agents; it only produces the final text report.
        pre_computed_note = (
            "\nIMPORTANT: The sections marked AUTHORITATIVE contain the exact numbers used in "
            "the dashboard charts. Your report MUST reference these exact values — do not "
            "recalculate or substitute different numbers.\n"
            if pre_computed else ""
        )

        synthesis_prompt = (
            f'The industrial engineer asked: "{user_request}"\n\n'
            "The following specialist agents/tools have already run. Synthesize their results "
            "into a clear executive report.\n"
            + pre_computed_note + "\n"
            + "\n\n".join(result_sections)
            + "\n\nProvide a structured final report: key findings, buffer sizes (if applicable), "
            "staffing recommendations (if applicable), simulation summary (if applicable), "
            "and actionable conclusions."
        )

        # Call the LLM directly without tools to prevent re-invocation of agents
        import anthropic as _anthropic
        client = _anthropic.Anthropic()
        response = client.messages.create(
            model=self.model,
            max_tokens=4096,
            system=self.system_prompt,
            messages=[{"role": "user", "content": synthesis_prompt}],
        )
        # Capture synthesis tokens in orchestrator's own metrics
        self.api_calls = getattr(self, "api_calls", 0) + 1
        self.input_tokens = getattr(self, "input_tokens", 0) + response.usage.input_tokens
        self.output_tokens = getattr(self, "output_tokens", 0) + response.usage.output_tokens
        self.end_time = time.time()

        return "".join(
            block.text for block in response.content if hasattr(block, "text")
        )
