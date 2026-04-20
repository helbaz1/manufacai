"""High-level API for the Manufacturing Agents system.

Provides a single run_analysis() function that:
1. Runs the orchestrator (LLM) for the natural language analysis report
2. Calls tool functions directly for structured chart data (fast, no LLM cost)

Used by the Streamlit app and any other frontend.
"""

import json
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Callable

from manufacturing_agents.tools.buffer_tools import (
    calculate_mm1_metrics,
    calculate_mmc_metrics,
    optimize_buffer_size,
    detect_bottleneck,
)
from manufacturing_agents.tools.simulation_tools import run_serial_line_simulation


@dataclass
class AnalysisResult:
    """Structured result returned to the UI after a complete analysis."""
    text_report: str = ""

    # Chart data (from direct tool calls — no LLM cost)
    station_utilizations: dict = field(default_factory=dict)   # {station_id: float}
    buffer_sizes: dict = field(default_factory=dict)           # {buffer_id: int}
    buffer_blocking_probs: dict = field(default_factory=dict)  # {buffer_id: float}
    oee_values: dict = field(default_factory=dict)             # {station_id: float}
    station_names: dict = field(default_factory=dict)          # {station_id: name}

    # KPI summary
    throughput: float = 0.0
    lead_time_hours: float = 0.0
    avg_wip: float = 0.0
    bottleneck_station: str = ""
    confidence_intervals: dict = field(default_factory=dict)

    # Execution metrics
    orchestrator_metrics: dict = field(default_factory=dict)
    total_execution_seconds: float = 0.0
    error: str = ""                                             # Non-empty if something failed

    # NL extraction mode
    extracted_config: dict = field(default_factory=dict)        # Only set for NL extraction mode

    # Metadata for persistence
    timestamp: str = ""
    line_config_snapshot: dict = field(default_factory=dict)
    user_request_snapshot: str = ""

    def to_dict(self) -> dict:
        """Serialize to JSON-safe dict."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "AnalysisResult":
        """Reconstruct from dict."""
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in valid_keys})

    def save(self, directory: str | Path | None = None) -> Path:
        """Persist result to disk. Returns the saved file path."""
        save_dir = Path(directory) if directory else (
            Path(__file__).parent / "evaluation" / "results" / "app_runs"
        )
        save_dir.mkdir(parents=True, exist_ok=True)
        ts = self.timestamp or datetime.now().strftime("%Y%m%d_%H%M%S")
        name = self.line_config_snapshot.get("line_name", "analysis").replace(" ", "_")
        filepath = save_dir / f"run_{name}_{ts}.json"
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        return filepath

    @classmethod
    def load(cls, filepath: str | Path) -> "AnalysisResult":
        """Load a saved result from disk."""
        with open(filepath, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @staticmethod
    def list_saved(directory: str | Path | None = None) -> list[dict]:
        """List all saved runs with metadata. Returns list of {path, name, timestamp, line_name}."""
        save_dir = Path(directory) if directory else (
            Path(__file__).parent / "evaluation" / "results" / "app_runs"
        )
        if not save_dir.exists():
            return []
        runs = []
        for f in sorted(save_dir.glob("run_*.json"), reverse=True):
            try:
                with open(f, "r", encoding="utf-8") as fh:
                    d = json.load(fh)
                runs.append({
                    "path": str(f),
                    "filename": f.name,
                    "timestamp": d.get("timestamp", ""),
                    "line_name": d.get("line_config_snapshot", {}).get("line_name", "Unknown"),
                    "throughput": d.get("throughput", 0),
                    "bottleneck": d.get("bottleneck_station", ""),
                    "error": d.get("error", ""),
                })
            except Exception:
                continue
        return runs


def _run_buffer_analysis(line_config: dict) -> dict:
    """Calculate buffer sizes and utilizations using queueing theory tools directly.

    Returns:
        dict with buffer_sizes, blocking_probs, utilizations, bottleneck
    """
    stations = line_config.get("stations", [])
    arrival_rate = line_config.get("arrival_rate", 25)

    buffer_sizes = {}
    blocking_probs = {}
    utilizations = {}

    for i, sc in enumerate(stations):
        sid = sc["station_id"]
        mu_per_machine = 3600.0 / sc["processing_time_mean"]  # parts/hour
        n_machines = sc.get("num_machines", 1)

        if n_machines == 1:
            result = calculate_mm1_metrics(arrival_rate, mu_per_machine)
        else:
            result = calculate_mmc_metrics(arrival_rate, mu_per_machine, n_machines)

        utilizations[sid] = result.get("rho", 0.0)

        # Buffer between this station and the next (or exit for last station)
        if i < len(stations) - 1:
            upstream_id = sid
            downstream_id = stations[i + 1]["station_id"]
            bid = "B_{}_{}".format(upstream_id, downstream_id)
        else:
            # Exit buffer after the last station
            bid = "B_{}_exit".format(sid)

        opt = optimize_buffer_size(arrival_rate, mu_per_machine, 0.01, 50)
        buffer_sizes[bid] = opt.get("optimal_buffer_size", 5)
        blocking_probs[bid] = opt.get("actual_blocking_prob", 0.0)

    return {
        "buffer_sizes": buffer_sizes,
        "blocking_probs": blocking_probs,
        "utilizations": utilizations,
    }


def _run_simulation_analysis(line_config: dict, buffer_sizes: dict) -> dict:
    """Run a quick simulation for KPI chart data.

    Uses fewer replications than the CLI for faster UI response.
    """
    stations_config = [
        {
            "station_id": s["station_id"],
            "processing_time_mean": s["processing_time_mean"],
            # Default: CV = 10% when std dev is missing (standard IE assumption)
            "processing_time_std": s.get(
                "processing_time_std",
                round(s["processing_time_mean"] * 0.10, 2),
            ),
            "num_machines": s.get("num_machines", 1),
            "mtbf": s.get("mtbf"),
            "mttr": s.get("mttr"),
            "quality_rate": s.get("quality_rate", 1.0),
        }
        for s in line_config.get("stations", [])
    ]

    # Use buffer_sizes with defaults for any missing buffers
    complete_buffer_sizes = {}
    stations = line_config.get("stations", [])
    for i in range(len(stations) - 1):
        bid = "B_{}_{}".format(stations[i]["station_id"], stations[i + 1]["station_id"])
        complete_buffer_sizes[bid] = buffer_sizes.get(bid, 5)

    result = run_serial_line_simulation(
        stations_config=stations_config,
        buffer_sizes=complete_buffer_sizes,
        arrival_rate=line_config.get("arrival_rate", 25),
        sim_duration_hours=30,
        warmup_hours=5,
        num_replications=10,   # Fewer reps for faster UI response
        random_seed=42,
    )
    return result


def run_analysis(
    api_key: str,
    user_request: str,
    line_config: dict,
    progress_callback: Callable[[str], None] | None = None,
) -> AnalysisResult:
    """Run the full manufacturing line analysis.

    Args:
        api_key: Anthropic API key.
        user_request: Natural language request from the user.
        line_config: ManufacturingLineInput as dict.
        progress_callback: Optional callable to report progress steps (for UI).

    Returns:
        AnalysisResult with text report and structured chart data.
    """
    result = AnalysisResult()
    start_time = time.time()

    def _progress(msg: str):
        if progress_callback:
            progress_callback(msg)

    try:
        # Set API key
        os.environ["ANTHROPIC_API_KEY"] = api_key

        # Determine which agents are needed based on user request
        from manufacturing_agents.agents.orchestrator import _determine_required_agents
        routing = _determine_required_agents(user_request)
        need_buffer     = routing["need_buffer"]
        need_simulation = routing["need_simulation"]

        _progress(f"Routing: {routing['description']}")

        # Collect station names for display
        result.station_names = {
            s["station_id"]: s.get("name", s["station_id"])
            for s in line_config.get("stations", [])
        }

        buffer_data = {"buffer_sizes": {}, "blocking_probs": {}, "utilizations": {}}

        # Step 1: Buffer analysis (fast, no LLM) — only when needed
        if need_buffer or need_simulation:
            _progress("Calculating buffer sizes (queueing theory)...")
            buffer_data = _run_buffer_analysis(line_config)
            result.buffer_sizes = buffer_data["buffer_sizes"]
            result.buffer_blocking_probs = buffer_data["blocking_probs"]
            result.station_utilizations = buffer_data["utilizations"]

        # Step 2: Simulation (fast, no LLM) — only when needed
        if need_simulation:
            _progress("Running simulation (10 replications)...")
            sim_data = _run_simulation_analysis(line_config, buffer_data["buffer_sizes"])
            result.station_utilizations = sim_data["station_utilizations"]
            result.oee_values = sim_data["station_oee"]
            result.throughput = sim_data["throughput"]
            result.lead_time_hours = sim_data["average_lead_time"]
            result.avg_wip = sim_data["average_wip"]
            result.bottleneck_station = sim_data["bottleneck_station"]
            result.confidence_intervals = sim_data.get("confidence_intervals", {})

        # Step 3: Orchestrator (LLM — produces natural language analysis)
        # Pass pre-computed structured data so the text report matches the charts exactly.
        _progress("Running AI orchestration (this may take 1-3 minutes)...")
        pre_computed: dict = {}
        if need_buffer or need_simulation:
            pre_computed["buffer_data"] = buffer_data
        if need_simulation:
            pre_computed["sim_data"] = sim_data

        from manufacturing_agents.agents.orchestrator import OrchestratorAgent
        orchestrator = OrchestratorAgent()
        result.text_report = orchestrator.orchestrate(
            user_request, line_config, pre_computed=pre_computed or None
        )
        result.orchestrator_metrics = orchestrator.get_metrics()

        _progress("Analysis complete!")

    except Exception as e:
        result.error = str(e)
        result.text_report = "Analysis failed: {}".format(e)

    result.total_execution_seconds = time.time() - start_time

    # Auto-save to disk
    result.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result.line_config_snapshot = line_config
    result.user_request_snapshot = user_request
    try:
        saved_path = result.save()
        if progress_callback:
            progress_callback(f"Results saved to {saved_path.name}")
    except Exception:
        pass  # Don't fail the analysis if save fails

    return result


def run_analysis_nl_extraction(
    api_key: str,
    user_request: str,
    progress_callback: Callable[[str], None] | None = None,
) -> AnalysisResult:
    """Run analysis with NL parameter extraction -- no structured config provided.

    The LLM must extract manufacturing line parameters from the natural language
    description before any analysis can run. This tests the system's ability to
    parse unstructured input into structured configs.
    """
    result = AnalysisResult()
    start_time = time.time()
    extraction_metrics = {}

    def _progress(msg):
        if progress_callback:
            progress_callback(msg)

    try:
        os.environ["ANTHROPIC_API_KEY"] = api_key
        import anthropic
        client = anthropic.Anthropic()

        _progress("Extracting parameters from natural language...")

        # Step 1: LLM extracts structured config from NL text
        extraction_prompt = (
            "You are an industrial engineering expert. Extract a structured "
            "manufacturing line configuration from the following natural language "
            "description.\n\n"
            "IMPORTANT RULES:\n"
            "- Extract ALL parameters that are explicitly stated\n"
            "- For missing parameters, use reasonable engineering defaults:\n"
            "  - processing_time_std: 10% of mean (CV=0.10) if not stated\n"
            "  - mtbf: 9999 (effectively no breakdowns) if not stated\n"
            "  - mttr: 1.0 hour if not stated\n"
            "  - operators_per_machine: 1 if not stated\n"
            "  - quality_rate: 1.0 if not stated\n"
            "  - shifts_per_day: 1 if not stated\n"
            "  - shift_hours: 8 if not stated\n"
            "- Convert all times to SECONDS for processing times and HOURS for "
            "MTBF/MTTR\n"
            "- If \"cycle time\" is given with a CV, compute std = mean * CV\n"
            "- If MTBF is given in days, convert to operating hours "
            "(shifts_per_day * shift_hours)\n"
            "- target_throughput = arrival_rate * shift_hours * shifts_per_day "
            "if not explicitly given\n\n"
            "Return ONLY a valid JSON object with this exact structure "
            "(no markdown, no explanation):\n"
            "{\n"
            '  "scenario_id": "NL_extracted",\n'
            '  "name": "Extracted Line Config",\n'
            '  "stations": [\n'
            "    {\n"
            '      "station_id": "WS1",\n'
            '      "name": "<station name>",\n'
            '      "processing_time_mean": <seconds>,\n'
            '      "processing_time_std": <seconds>,\n'
            '      "num_machines": <int>,\n'
            '      "mtbf": <hours>,\n'
            '      "mttr": <hours>,\n'
            '      "operators_per_machine": <int>,\n'
            '      "quality_rate": <0-1>\n'
            "    }\n"
            "  ],\n"
            '  "arrival_rate": <parts per hour>,\n'
            '  "target_throughput": <parts per shift>,\n'
            '  "shift_hours": <hours>,\n'
            '  "shifts_per_day": <int>,\n'
            '  "assumptions_made": ["list of assumptions for missing data"]\n'
            "}\n\n"
            "USER DESCRIPTION:\n"
            + user_request
        )

        extraction_response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            messages=[{"role": "user", "content": extraction_prompt}],
        )

        raw_text = extraction_response.content[0].text.strip()
        # Try to parse JSON (handle markdown code blocks)
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
            raw_text = raw_text.strip()

        extracted_config = json.loads(raw_text)
        extraction_metrics = {
            "extraction_input_tokens": extraction_response.usage.input_tokens,
            "extraction_output_tokens": extraction_response.usage.output_tokens,
            "assumptions_made": extracted_config.get("assumptions_made", []),
        }

        # Store extraction result for evaluation
        result.extracted_config = extracted_config

        _progress(
            "Extracted {} stations from NL description".format(
                len(extracted_config.get("stations", []))
            )
        )

        # Step 2: Run the standard analysis with the extracted config
        # Remove assumptions_made field before passing to analysis (not a valid config field)
        analysis_config = {
            k: v for k, v in extracted_config.items() if k != "assumptions_made"
        }

        # Now run standard analysis
        from manufacturing_agents.agents.orchestrator import _determine_required_agents
        routing = _determine_required_agents(user_request)
        need_buffer = routing["need_buffer"]
        need_simulation = routing["need_simulation"]

        _progress("Routing: {}".format(routing["description"]))

        result.station_names = {
            s["station_id"]: s.get("name", s["station_id"])
            for s in analysis_config.get("stations", [])
        }

        buffer_data = {"buffer_sizes": {}, "blocking_probs": {}, "utilizations": {}}

        if need_buffer or need_simulation:
            _progress("Calculating buffer sizes (queueing theory)...")
            buffer_data = _run_buffer_analysis(analysis_config)
            result.buffer_sizes = buffer_data["buffer_sizes"]
            result.buffer_blocking_probs = buffer_data["blocking_probs"]
            result.station_utilizations = buffer_data["utilizations"]

        if need_simulation:
            _progress("Running simulation...")
            sim_data = _run_simulation_analysis(
                analysis_config, buffer_data["buffer_sizes"]
            )
            result.station_utilizations = sim_data["station_utilizations"]
            result.oee_values = sim_data["station_oee"]
            result.throughput = sim_data["throughput"]
            result.lead_time_hours = sim_data["average_lead_time"]
            result.avg_wip = sim_data["average_wip"]
            result.bottleneck_station = sim_data["bottleneck_station"]
            result.confidence_intervals = sim_data.get("confidence_intervals", {})

        _progress("Running AI orchestration...")
        pre_computed = {}
        if need_buffer or need_simulation:
            pre_computed["buffer_data"] = buffer_data
        if need_simulation:
            pre_computed["sim_data"] = sim_data

        from manufacturing_agents.agents.orchestrator import OrchestratorAgent
        orchestrator = OrchestratorAgent()
        result.text_report = orchestrator.orchestrate(
            user_request, analysis_config, pre_computed=pre_computed or None
        )

        # Merge metrics
        orch_metrics = orchestrator.get_metrics()
        orch_metrics["extraction_input_tokens"] = extraction_metrics.get(
            "extraction_input_tokens", 0
        )
        orch_metrics["extraction_output_tokens"] = extraction_metrics.get(
            "extraction_output_tokens", 0
        )
        orch_metrics["total_tokens"] = (
            orch_metrics.get("total_tokens", 0)
            + extraction_metrics.get("extraction_input_tokens", 0)
            + extraction_metrics.get("extraction_output_tokens", 0)
        )
        orch_metrics["total_api_calls"] = orch_metrics.get("total_api_calls", 0) + 1
        result.orchestrator_metrics = orch_metrics

        _progress("Analysis complete!")

    except Exception as e:
        result.error = str(e)
        result.text_report = "Analysis failed: {}".format(e)
        import traceback
        traceback.print_exc()

    result.total_execution_seconds = time.time() - start_time
    result.timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result.user_request_snapshot = user_request

    try:
        saved_path = result.save()
    except Exception:
        pass

    return result
