"""Benchmark suite for evaluating the multi-agent manufacturing system.

Runs all scenarios against ground-truth analytical solutions and collects
accuracy metrics, token usage, and timing data for the paper.

Usage:
    python -m manufacturing_agents.evaluation.benchmark --api-key sk-ant-...
    python -m manufacturing_agents.evaluation.benchmark --scenarios S1 S3 S5
    python -m manufacturing_agents.evaluation.benchmark --mode ground-truth-only
"""

import argparse
import json
import os
import time

from dotenv import load_dotenv
load_dotenv(override=True)
from dataclasses import dataclass, field, asdict
from pathlib import Path

from manufacturing_agents.tools.buffer_tools import (
    calculate_mm1_metrics,
    calculate_mmc_metrics,
    optimize_buffer_size,
    detect_bottleneck,
)
from manufacturing_agents.tools.headcount_tools import (
    calculate_station_availability,
    calculate_oee,
)
from manufacturing_agents.api import _run_buffer_analysis, _run_simulation_analysis


# ─── Paths ────────────────────────────────────────────────────────────────────

SCENARIOS_DIR = Path(__file__).parent / "scenarios"
RESULTS_DIR = Path(__file__).parent / "results"


# ─── Ground Truth Computation ─────────────────────────────────────────────────

def compute_ground_truth(scenario: dict) -> dict:
    """Compute analytical ground-truth answers for a scenario.

    Uses the exact same queueing theory tools that agents use,
    so results are deterministic and verifiable.

    Returns:
        dict with buffer_sizes, utilizations, bottleneck, throughput, etc.
    """
    stations = scenario["stations"]
    lam = scenario["arrival_rate"]

    utilizations = {}
    buffer_sizes = {}
    blocking_probs = {}
    service_rates = {}

    for i, s in enumerate(stations):
        sid = s["station_id"]
        mu = 3600.0 / s["processing_time_mean"]
        n = s.get("num_machines", 1)
        service_rates[sid] = mu

        # Utilization
        if n == 1:
            r = calculate_mm1_metrics(lam, mu)
        else:
            r = calculate_mmc_metrics(lam, mu, n)

        utilizations[sid] = r.get("rho", 0.0)

        # Buffer sizing (M/M/1/K, ≤1% blocking)
        if i < len(stations) - 1:
            bid = f"B_{sid}_{stations[i + 1]['station_id']}"
        else:
            bid = f"B_{sid}_exit"

        opt = optimize_buffer_size(lam, mu, 0.01, 50)
        buffer_sizes[bid] = opt.get("optimal_buffer_size", -1)
        blocking_probs[bid] = opt.get("actual_blocking_prob", -1)

    # Bottleneck
    bn = detect_bottleneck(utilizations)

    # Min operators (sum of operators_per_machine * num_machines)
    min_operators = sum(
        s.get("operators_per_machine", 1) * s.get("num_machines", 1)
        for s in stations
    )

    # Throughput approximation (stable system: throughput ≈ arrival rate)
    throughput_approx = lam

    return {
        "scenario_id": scenario["scenario_id"],
        "scenario_name": scenario["name"],
        "service_rates": service_rates,
        "utilizations": utilizations,
        "buffer_sizes": buffer_sizes,
        "blocking_probs": blocking_probs,
        "bottleneck_station": bn["bottleneck_station"],
        "bottleneck_utilization": bn["bottleneck_utilization"],
        "min_operators": min_operators,
        "throughput_approx": throughput_approx,
        "num_stations": len(stations),
        "num_buffers": len(buffer_sizes),
    }


# ─── Scenario Loading ────────────────────────────────────────────────────────

def load_scenarios(scenario_ids: list[str] | None = None) -> list[dict]:
    """Load scenario JSON files from the scenarios directory.

    Args:
        scenario_ids: Optional list of scenario IDs to load (e.g., ["S1", "S3"]).
                      If None, loads all scenarios.

    Returns:
        List of scenario config dicts.
    """
    scenarios = []
    for path in sorted(SCENARIOS_DIR.glob("scenario_*.json")):
        with open(path) as f:
            cfg = json.load(f)
        if scenario_ids is None or cfg["scenario_id"] in scenario_ids:
            scenarios.append(cfg)
    return scenarios


# ─── Evaluation Metrics ──────────────────────────────────────────────────────

@dataclass
class ScenarioResult:
    """Result of evaluating one scenario with one method."""
    scenario_id: str
    scenario_name: str
    method: str  # "multi_agent", "single_agent", "no_tools", "direct_tools"

    # Accuracy metrics
    bottleneck_correct: bool = False
    buffer_accuracy_pct: float = 0.0   # % of buffers matching ground truth
    buffer_details: dict = field(default_factory=dict)  # per-buffer comparison
    utilization_mae: float = 0.0       # mean absolute error vs ground truth
    throughput_error_pct: float = 0.0  # % error vs ground truth

    # Efficiency metrics
    api_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    tool_calls: int = 0
    execution_time_seconds: float = 0.0

    # Raw data
    predicted_buffers: dict = field(default_factory=dict)
    predicted_bottleneck: str = ""
    predicted_utilizations: dict = field(default_factory=dict)
    predicted_throughput: float = 0.0
    ground_truth: dict = field(default_factory=dict)
    error_message: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BenchmarkReport:
    """Aggregated results across all scenarios for one method."""
    method: str
    scenario_results: list[ScenarioResult] = field(default_factory=list)
    timestamp: str = ""

    @property
    def num_scenarios(self) -> int:
        return len(self.scenario_results)

    @property
    def avg_buffer_accuracy(self) -> float:
        if not self.scenario_results:
            return 0.0
        return sum(r.buffer_accuracy_pct for r in self.scenario_results) / len(self.scenario_results)

    @property
    def bottleneck_accuracy(self) -> float:
        if not self.scenario_results:
            return 0.0
        correct = sum(1 for r in self.scenario_results if r.bottleneck_correct)
        return (correct / len(self.scenario_results)) * 100

    @property
    def avg_tokens(self) -> float:
        if not self.scenario_results:
            return 0.0
        return sum(r.total_tokens for r in self.scenario_results) / len(self.scenario_results)

    @property
    def avg_time(self) -> float:
        if not self.scenario_results:
            return 0.0
        return sum(r.execution_time_seconds for r in self.scenario_results) / len(self.scenario_results)

    @property
    def total_cost_estimate(self) -> float:
        """Cost estimate using Anthropic pricing (April 2026).

        Multi-agent: ~40% Sonnet 4 ($3/$15 per 1M) + ~60% Haiku 4.5 ($0.80/$4 per 1M)
        Single-agent/no-tools: 100% Haiku 4.5 ($0.80/$4 per 1M)
        Direct-tools: $0 (no LLM)
        """
        total_input = sum(r.input_tokens for r in self.scenario_results)
        total_output = sum(r.output_tokens for r in self.scenario_results)
        if self.method == "multi_agent":
            input_rate = 0.4 * 3.0 + 0.6 * 0.80   # $1.68/1M
            output_rate = 0.4 * 15.0 + 0.6 * 4.0   # $8.40/1M
        elif self.method == "direct_tools":
            return 0.0
        else:
            input_rate = 0.80
            output_rate = 4.0
        return (total_input * input_rate + total_output * output_rate) / 1_000_000

    def summary_table(self) -> str:
        """Generate a summary table for the paper."""
        lines = [
            f"{'Scenario':<12} {'Bottleneck':>10} {'Buffer%':>8} {'Util MAE':>9} "
            f"{'Tokens':>8} {'Time(s)':>8} {'API':>4} {'Tools':>6}",
            "-" * 75,
        ]
        for r in self.scenario_results:
            bn = "PASS" if r.bottleneck_correct else "FAIL"
            lines.append(
                f"{r.scenario_id:<12} {bn:>10} {r.buffer_accuracy_pct:>7.1f}% "
                f"{r.utilization_mae:>9.4f} {r.total_tokens:>8,} "
                f"{r.execution_time_seconds:>8.1f} {r.api_calls:>4} {r.tool_calls:>6}"
            )
        lines.append("-" * 75)
        lines.append(
            f"{'AVERAGE':<12} {self.bottleneck_accuracy:>9.0f}% "
            f"{self.avg_buffer_accuracy:>7.1f}% {'':>9} "
            f"{self.avg_tokens:>8,.0f} {self.avg_time:>8.1f}"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "timestamp": self.timestamp,
            "num_scenarios": self.num_scenarios,
            "avg_buffer_accuracy": round(self.avg_buffer_accuracy, 2),
            "bottleneck_accuracy": round(self.bottleneck_accuracy, 2),
            "avg_tokens": round(self.avg_tokens, 0),
            "avg_time": round(self.avg_time, 2),
            "total_cost_estimate": round(self.total_cost_estimate, 4),
            "scenario_results": [r.to_dict() for r in self.scenario_results],
        }

    def save(self, output_dir: Path | None = None):
        """Save report to JSON."""
        out = output_dir or RESULTS_DIR
        out.mkdir(parents=True, exist_ok=True)
        filepath = out / f"benchmark_{self.method}_{self.timestamp}.json"
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        return filepath


# ─── Evaluation Functions ────────────────────────────────────────────────────

def evaluate_direct_tools(scenario: dict, ground_truth: dict) -> ScenarioResult:
    """Baseline C: Direct tool calls (no LLM).

    Calls _run_buffer_analysis() directly — pure programmatic calculation.
    This is the fastest and cheapest baseline.
    """
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="direct_tools",
    )

    t0 = time.time()

    try:
        buffer_data = _run_buffer_analysis(scenario)
        sim_data = _run_simulation_analysis(scenario, buffer_data["buffer_sizes"])

        result.predicted_buffers = buffer_data["buffer_sizes"]
        result.predicted_utilizations = buffer_data.get("utilizations", {})
        result.predicted_throughput = sim_data.get("throughput", 0.0)

        # Bottleneck from utilizations
        if result.predicted_utilizations:
            bn = detect_bottleneck(result.predicted_utilizations)
            result.predicted_bottleneck = bn["bottleneck_station"]
        else:
            result.predicted_bottleneck = sim_data.get("bottleneck_station", "")

        # Compare with ground truth
        _compare_with_ground_truth(result, ground_truth)

    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = ground_truth
    return result


def evaluate_multi_agent(
    scenario: dict, ground_truth: dict, api_key: str
) -> ScenarioResult:
    """Our method: Full multi-agent system with orchestrator.

    Runs the complete pipeline: orchestrator → buffer agent → headcount agent
    → simulation agent → validation agent.
    """
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="multi_agent",
    )

    t0 = time.time()

    try:
        os.environ["ANTHROPIC_API_KEY"] = api_key

        from manufacturing_agents.api import run_analysis

        request = (
            "Analyze this manufacturing line. Calculate optimal buffer sizes "
            "between all stations (including exit buffer), determine headcount, "
            "identify the bottleneck, and run simulation to validate. "
            f"Service rates are computed as μ = 3600 / processing_time_mean. "
            "Use M/M/1/K with 1% blocking target for buffer sizing."
        )

        analysis = run_analysis(api_key, request, scenario, progress_callback=None)

        result.predicted_buffers = analysis.buffer_sizes
        result.predicted_utilizations = analysis.station_utilizations
        result.predicted_throughput = analysis.throughput or 0.0
        result.predicted_bottleneck = analysis.bottleneck_station or ""

        # Extract aggregated metrics (orchestrator + all sub-agents)
        metrics = analysis.orchestrator_metrics or {}
        result.api_calls = metrics.get("total_api_calls", metrics.get("api_calls", 0))
        result.input_tokens = metrics.get("total_input_tokens", metrics.get("input_tokens", 0))
        result.output_tokens = metrics.get("total_output_tokens", metrics.get("output_tokens", 0))
        result.total_tokens = metrics.get("total_tokens", result.input_tokens + result.output_tokens)
        result.tool_calls = metrics.get("total_tool_calls", metrics.get("tool_calls", 0))

        _compare_with_ground_truth(result, ground_truth)

    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = ground_truth
    return result


def evaluate_no_tools(
    scenario: dict, ground_truth: dict, api_key: str
) -> ScenarioResult:
    """Baseline A: Single LLM with NO tools.

    Sends the same prompt to Claude but without any tool definitions.
    The LLM must generate all numbers from its own knowledge.
    """
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="no_tools",
    )

    t0 = time.time()

    try:
        import anthropic
        import re

        client = anthropic.Anthropic(api_key=api_key)

        stations_desc = json.dumps(scenario["stations"], indent=2)
        prompt = (
            f"You are an industrial engineer. Given this manufacturing line:\n"
            f"Arrival rate: {scenario['arrival_rate']} parts/hr\n"
            f"Stations:\n{stations_desc}\n\n"
            f"Calculate:\n"
            f"1. Service rate μ = 3600 / processing_time_mean for each station\n"
            f"2. Utilization ρ = λ/μ for single-machine stations, ρ = λ/(c×μ) for multi-machine\n"
            f"3. Optimal buffer sizes using M/M/1/K model with ≤1% blocking probability\n"
            f"4. Identify the bottleneck station\n\n"
            f"Return your answer as JSON with this exact format:\n"
            f'{{"bottleneck_station": "WSx", '
            f'"buffer_sizes": {{"B_WS1_WS2": K, ...}}, '
            f'"utilizations": {{"WS1": rho, ...}}}}'
        )

        response = client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=2048,
            messages=[{"role": "user", "content": prompt}],
        )

        result.api_calls = 1
        result.input_tokens = response.usage.input_tokens
        result.output_tokens = response.usage.output_tokens
        result.total_tokens = result.input_tokens + result.output_tokens

        # Parse response
        text = response.content[0].text
        # Try to extract JSON from the response
        json_match = re.search(r"\{[\s\S]*\}", text)
        if json_match:
            parsed = json.loads(json_match.group())
            result.predicted_bottleneck = parsed.get("bottleneck_station", "")
            result.predicted_buffers = parsed.get("buffer_sizes", {})
            result.predicted_utilizations = {
                k: float(v) for k, v in parsed.get("utilizations", {}).items()
            }

        _compare_with_ground_truth(result, ground_truth)

    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = ground_truth
    return result


def evaluate_single_agent(
    scenario: dict, ground_truth: dict, api_key: str
) -> ScenarioResult:
    """Baseline B: Single agent with ALL tools (no specialization).

    One agent has access to all 17 tools. Tests whether multi-agent
    specialization improves accuracy over a single generalist agent.
    """
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="single_agent",
    )

    t0 = time.time()

    try:
        os.environ["ANTHROPIC_API_KEY"] = api_key

        from manufacturing_agents.agents.base_agent import BaseAgent
        from manufacturing_agents.tools.buffer_tools import (
            BUFFER_TOOL_DEFINITIONS, BUFFER_TOOL_HANDLERS,
        )
        from manufacturing_agents.tools.headcount_tools import (
            HEADCOUNT_TOOL_DEFINITIONS, HEADCOUNT_TOOL_HANDLERS,
        )

        # Combine all tools into one agent
        all_tools = BUFFER_TOOL_DEFINITIONS + HEADCOUNT_TOOL_DEFINITIONS
        all_handlers = {**BUFFER_TOOL_HANDLERS, **HEADCOUNT_TOOL_HANDLERS}

        stations = scenario["stations"]
        station_ids = [s["station_id"] for s in stations]

        # Build explicit buffer key list so agent knows exact naming convention
        buffer_keys = []
        for i in range(len(stations) - 1):
            buffer_keys.append(f"B_{stations[i]['station_id']}_{stations[i+1]['station_id']}")
        buffer_keys.append(f"B_{stations[-1]['station_id']}_exit")
        buffer_keys_str = ", ".join(f'"{k}"' for k in buffer_keys)

        system_prompt = (
            "You are an industrial engineering expert. You have access to "
            "queueing theory tools (M/M/1, M/M/c, M/M/1/K) and headcount "
            "planning tools (takt time, OEE, operators needed). "
            "Always use tools for ALL calculations — never estimate numbers. "
            "After completing your analysis, you MUST output a JSON block "
            "in exactly this format (use triple backticks and 'json' label):\n"
            "```json\n"
            '{"bottleneck_station": "WSx", '
            '"buffer_sizes": {"B_WSa_WSb": K, ...}, '
            '"utilizations": {"WS1": rho, ...}}\n'
            "```"
        )

        agent = BaseAgent(
            name="single_generalist",
            system_prompt=system_prompt,
            tools=all_tools,
            tool_handlers=all_handlers,
            model="claude-haiku-4-5-20251001",
        )

        task = (
            f"Analyze this manufacturing line (arrival_rate={scenario['arrival_rate']} parts/hr). "
            f"Service rate mu = 3600 / processing_time_mean. "
            f"For each station calculate utilization, then use optimize_buffer_size "
            f"(target_blocking_prob=0.01) for each buffer. "
            f"Buffer keys to compute: {buffer_keys_str}. "
            f"Use detect_bottleneck to identify the bottleneck. "
            f"End with the required JSON block."
        )

        response_text = agent.run(task, context=scenario)

        # Collect metrics
        metrics = agent.get_metrics()
        result.api_calls = metrics["api_calls"]
        result.input_tokens = metrics["input_tokens"]
        result.output_tokens = metrics["output_tokens"]
        result.total_tokens = result.input_tokens + result.output_tokens
        result.tool_calls = metrics["tool_calls"]

        # Parse structured output — extract the trailing JSON block
        _parse_agent_response(result, response_text, ground_truth)
        _compare_with_ground_truth(result, ground_truth)

    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = ground_truth
    return result


# ─── Helper Functions ────────────────────────────────────────────────────────

def _compare_with_ground_truth(result: ScenarioResult, gt: dict):
    """Compare predicted results against ground truth and set accuracy metrics."""
    # Bottleneck accuracy
    result.bottleneck_correct = (
        result.predicted_bottleneck == gt["bottleneck_station"]
    )

    # Buffer accuracy (exact match %)
    gt_buffers = gt["buffer_sizes"]
    pred_buffers = result.predicted_buffers
    if gt_buffers:
        matches = 0
        details = {}
        for bid, expected_k in gt_buffers.items():
            actual_k = pred_buffers.get(bid, None)
            match = actual_k == expected_k
            if match:
                matches += 1
            details[bid] = {
                "expected": expected_k,
                "actual": actual_k,
                "match": match,
            }
        result.buffer_accuracy_pct = (matches / len(gt_buffers)) * 100
        result.buffer_details = details

    # Utilization MAE
    gt_utils = gt["utilizations"]
    pred_utils = result.predicted_utilizations
    if gt_utils and pred_utils:
        errors = []
        for sid, expected_rho in gt_utils.items():
            pred_rho = pred_utils.get(sid, 0.0)
            errors.append(abs(expected_rho - pred_rho))
        result.utilization_mae = sum(errors) / len(errors) if errors else 0.0

    # Throughput error
    gt_tp = gt["throughput_approx"]
    if gt_tp and result.predicted_throughput:
        result.throughput_error_pct = (
            abs(result.predicted_throughput - gt_tp) / gt_tp * 100
        )


def _parse_agent_response(result: ScenarioResult, text: str, gt: dict):
    """Parse agent text response for buffer sizes, bottleneck, and utilizations.

    Priority order:
    1. JSON code block (```json ... ```) — most reliable
    2. Inline JSON object containing buffer_sizes key
    3. Regex patterns for natural language output
    """
    import re

    # ── Strategy 1: Extract ```json ... ``` block ──────────────────────────
    json_block = re.search(r"```json\s*(\{[\s\S]*?\})\s*```", text, re.I)
    if json_block:
        try:
            parsed = json.loads(json_block.group(1))
            _apply_parsed_json(result, parsed)
            return
        except (json.JSONDecodeError, KeyError):
            pass

    # ── Strategy 2: Any JSON object with buffer_sizes key ─────────────────
    json_obj = re.search(r'\{[^{}]*"buffer_sizes"[^{}]*\}', text, re.DOTALL)
    if json_obj:
        try:
            parsed = json.loads(json_obj.group(0))
            _apply_parsed_json(result, parsed)
            return
        except (json.JSONDecodeError, KeyError):
            pass

    # ── Strategy 3: Regex fallback for natural language ───────────────────
    # Bottleneck
    bn_match = re.search(r"(?:bottleneck|highest utilization)[:\s]*(WS\d+)", text, re.I)
    if bn_match:
        result.predicted_bottleneck = bn_match.group(1)

    # Buffer sizes: "B_WS1_WS2: 6" or "B_WS1_WS2 = 6" or "B_WS1_WS2: K=6"
    buffer_pattern = re.compile(
        r"(B_WS\w+_(?:WS\w+|exit))\s*[=:]\s*(?:K\s*=\s*)?(\d+)", re.I
    )
    for match in buffer_pattern.finditer(text):
        result.predicted_buffers[match.group(1)] = int(match.group(2))

    # Utilizations: "WS1: 0.75" or "WS1 rho=0.75" or "WS1 utilization: 0.75"
    util_pattern = re.compile(
        r"(WS\d+)[^a-zA-Z]*(?:rho|utilization)[^0-9]*([0-9]+\.?[0-9]*)", re.I
    )
    for match in util_pattern.finditer(text):
        result.predicted_utilizations[match.group(1)] = float(match.group(2))


def _apply_parsed_json(result: ScenarioResult, parsed: dict):
    """Apply a successfully parsed JSON dict to a ScenarioResult."""
    if "bottleneck_station" in parsed:
        result.predicted_bottleneck = parsed["bottleneck_station"]
    if "buffer_sizes" in parsed:
        result.predicted_buffers = {k: int(v) for k, v in parsed["buffer_sizes"].items()}
    if "utilizations" in parsed:
        result.predicted_utilizations = {
            k: float(v) for k, v in parsed["utilizations"].items()
        }


# ─── Main Runner ─────────────────────────────────────────────────────────────

def run_benchmark(
    api_key: str | None = None,
    scenario_ids: list[str] | None = None,
    methods: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, BenchmarkReport]:
    """Run the full benchmark suite.

    Args:
        api_key: Anthropic API key (required for LLM-based methods).
        scenario_ids: Optional list of scenario IDs to run.
        methods: Methods to evaluate. Default: all.
                 Options: "direct_tools", "multi_agent", "no_tools", "single_agent"
        verbose: Print progress to stdout.

    Returns:
        Dict of method_name -> BenchmarkReport.
    """
    from datetime import datetime

    if methods is None:
        methods = ["direct_tools"]
        if api_key:
            methods.extend(["multi_agent", "no_tools", "single_agent"])

    scenarios = load_scenarios(scenario_ids)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if verbose:
        print(f"Running benchmark: {len(scenarios)} scenarios × {len(methods)} methods")
        print(f"Scenarios: {[s['scenario_id'] for s in scenarios]}")
        print(f"Methods: {methods}")
        print()

    # Compute ground truth for all scenarios
    ground_truths = {}
    for sc in scenarios:
        gt = compute_ground_truth(sc)
        ground_truths[sc["scenario_id"]] = gt
        if verbose:
            print(f"Ground truth {sc['scenario_id']}: bottleneck={gt['bottleneck_station']}, "
                  f"buffers={gt['buffer_sizes']}")

    if verbose:
        print()

    # Run each method
    reports = {}
    for method in methods:
        report = BenchmarkReport(method=method, timestamp=timestamp)

        if verbose:
            print(f"{'='*60}")
            print(f"Method: {method}")
            print(f"{'='*60}")

        for sc in scenarios:
            gt = ground_truths[sc["scenario_id"]]

            if verbose:
                print(f"  {sc['scenario_id']}: {sc['name']}...", end=" ", flush=True)

            if method == "direct_tools":
                sr = evaluate_direct_tools(sc, gt)
            elif method == "multi_agent":
                sr = evaluate_multi_agent(sc, gt, api_key)
            elif method == "no_tools":
                sr = evaluate_no_tools(sc, gt, api_key)
            elif method == "single_agent":
                sr = evaluate_single_agent(sc, gt, api_key)
            else:
                raise ValueError(f"Unknown method: {method}")

            report.scenario_results.append(sr)

            if verbose:
                status = "PASS" if sr.bottleneck_correct else "FAIL"
                print(f"bn={status} buf={sr.buffer_accuracy_pct:.0f}% "
                      f"t={sr.execution_time_seconds:.1f}s "
                      f"tok={sr.total_tokens:,}")
                if sr.error_message:
                    print(f"    ERROR: {sr.error_message[:100]}")

        # Save report
        filepath = report.save()
        reports[method] = report

        if verbose:
            print()
            print(report.summary_table())
            print(f"\nSaved to: {filepath}")
            print()

    return reports


# ─── CLI ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Run manufacturing agents benchmark suite"
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("ANTHROPIC_API_KEY", ""),
        help="Anthropic API key (or set ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "--scenarios",
        nargs="*",
        default=None,
        help="Scenario IDs to run (e.g., S1 S3). Default: all",
    )
    parser.add_argument(
        "--methods",
        nargs="*",
        default=None,
        help="Methods to evaluate (direct_tools, multi_agent, no_tools, single_agent)",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "ground-truth-only", "direct-only"],
        default="full",
        help="Run mode: full (all methods), ground-truth-only (just compute GT), direct-only (no LLM)",
    )

    args = parser.parse_args()

    if args.mode == "ground-truth-only":
        scenarios = load_scenarios(args.scenarios)
        print("Ground Truth Results")
        print("=" * 60)
        for sc in scenarios:
            gt = compute_ground_truth(sc)
            print(f"\n{gt['scenario_id']}: {gt['scenario_name']}")
            print(f"  Bottleneck: {gt['bottleneck_station']} (rho={gt['bottleneck_utilization']:.4f})")
            print(f"  Buffers: {gt['buffer_sizes']}")
            print(f"  Utilizations: {json.dumps({k: round(v, 4) for k, v in gt['utilizations'].items()})}")
            print(f"  Min operators: {gt['min_operators']}")
        return

    if args.mode == "direct-only":
        args.methods = ["direct_tools"]

    reports = run_benchmark(
        api_key=args.api_key,
        scenario_ids=args.scenarios,
        methods=args.methods,
    )

    # Print comparison table if multiple methods
    if len(reports) > 1:
        print("\n" + "=" * 60)
        print("COMPARISON SUMMARY")
        print("=" * 60)
        print(f"{'Method':<16} {'Bottleneck%':>11} {'Buffer%':>8} {'Avg Tokens':>11} {'Avg Time':>9} {'Cost$':>7}")
        print("-" * 65)
        for method, report in reports.items():
            print(
                f"{method:<16} {report.bottleneck_accuracy:>10.0f}% "
                f"{report.avg_buffer_accuracy:>7.1f}% "
                f"{report.avg_tokens:>11,.0f} "
                f"{report.avg_time:>8.1f}s "
                f"${report.total_cost_estimate:>6.4f}"
            )


if __name__ == "__main__":
    main()
