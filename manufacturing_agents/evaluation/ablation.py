"""Ablation study for the multi-agent manufacturing system.

Tests the contribution of each component by removing it and measuring impact.

Ablation variants:
  A1: Full system (control)
  A2: Without validation agent
  A3: Without simulation (analytical only)
  A4: All Haiku models (no Sonnet)
  A5: Fixed pipeline (no orchestrator LLM routing)

Usage:
    python -m manufacturing_agents.evaluation.ablation --scenarios S1 S3
"""

import argparse
import json
import os
import time
from pathlib import Path
from datetime import datetime

from dotenv import load_dotenv
load_dotenv(override=True)

from manufacturing_agents.evaluation.benchmark import (
    SCENARIOS_DIR, RESULTS_DIR,
    compute_ground_truth, load_scenarios,
    ScenarioResult, BenchmarkReport,
    _compare_with_ground_truth,
)
from manufacturing_agents.api import _run_buffer_analysis, _run_simulation_analysis
from manufacturing_agents.tools.buffer_tools import detect_bottleneck


def _run_full_system(scenario: dict, gt: dict, api_key: str) -> ScenarioResult:
    """A1: Full multi-agent system (control)."""
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="A1_full_system",
    )
    t0 = time.time()
    try:
        os.environ["ANTHROPIC_API_KEY"] = api_key
        from manufacturing_agents.api import run_analysis

        request = (
            "Analyze this manufacturing line. Calculate optimal buffer sizes, "
            "determine headcount, identify the bottleneck, run simulation, "
            "and validate results. Use M/M/1/K with 1% blocking target."
        )
        analysis = run_analysis(api_key, request, scenario, progress_callback=None)

        result.predicted_buffers = analysis.buffer_sizes
        result.predicted_utilizations = analysis.station_utilizations
        result.predicted_throughput = analysis.throughput or 0.0
        result.predicted_bottleneck = analysis.bottleneck_station or ""

        metrics = analysis.orchestrator_metrics or {}
        result.api_calls = metrics.get("total_api_calls", metrics.get("api_calls", 0))
        result.input_tokens = metrics.get("total_input_tokens", metrics.get("input_tokens", 0))
        result.output_tokens = metrics.get("total_output_tokens", metrics.get("output_tokens", 0))
        result.total_tokens = result.input_tokens + result.output_tokens
        result.tool_calls = metrics.get("total_tool_calls", metrics.get("tool_calls", 0))

        _compare_with_ground_truth(result, gt)
    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = gt
    return result


def _run_without_validation(scenario: dict, gt: dict, api_key: str) -> ScenarioResult:
    """A2: System without the validation agent."""
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="A2_no_validation",
    )
    t0 = time.time()
    try:
        os.environ["ANTHROPIC_API_KEY"] = api_key

        # Use orchestrator but with a request that skips validation
        from manufacturing_agents.api import run_analysis

        request = (
            "Analyze this manufacturing line. Calculate optimal buffer sizes, "
            "determine headcount, and identify the bottleneck. "
            "Do NOT run validation. Use M/M/1/K with 1% blocking target."
        )
        analysis = run_analysis(api_key, request, scenario, progress_callback=None)

        result.predicted_buffers = analysis.buffer_sizes
        result.predicted_utilizations = analysis.station_utilizations
        result.predicted_throughput = analysis.throughput or 0.0
        result.predicted_bottleneck = analysis.bottleneck_station or ""

        metrics = analysis.orchestrator_metrics or {}
        result.api_calls = metrics.get("total_api_calls", metrics.get("api_calls", 0))
        result.input_tokens = metrics.get("total_input_tokens", metrics.get("input_tokens", 0))
        result.output_tokens = metrics.get("total_output_tokens", metrics.get("output_tokens", 0))
        result.total_tokens = result.input_tokens + result.output_tokens
        result.tool_calls = metrics.get("total_tool_calls", metrics.get("tool_calls", 0))

        _compare_with_ground_truth(result, gt)
    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = gt
    return result


def _run_without_simulation(scenario: dict, gt: dict, api_key: str) -> ScenarioResult:
    """A3: Analytical only — no simulation agent, direct tool calls."""
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="A3_no_simulation",
    )
    t0 = time.time()
    try:
        # Pure analytical: buffer tools + detect bottleneck (no LLM, no simulation)
        buffer_data = _run_buffer_analysis(scenario)
        result.predicted_buffers = buffer_data["buffer_sizes"]
        result.predicted_utilizations = buffer_data.get("utilizations", {})

        if result.predicted_utilizations:
            bn = detect_bottleneck(result.predicted_utilizations)
            result.predicted_bottleneck = bn["bottleneck_station"]

        # Throughput from analytical (stable system: throughput ~ arrival_rate)
        result.predicted_throughput = scenario.get("arrival_rate", 0)

        # No LLM calls — purely programmatic
        result.api_calls = 0
        result.input_tokens = 0
        result.output_tokens = 0
        result.total_tokens = 0
        result.tool_calls = 0

        _compare_with_ground_truth(result, gt)
    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = gt
    return result


def _run_all_haiku(scenario: dict, gt: dict, api_key: str) -> ScenarioResult:
    """A4: All agents use Haiku (cheapest model) instead of Sonnet for orchestrator/sim."""
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="A4_all_haiku",
    )
    t0 = time.time()
    try:
        os.environ["ANTHROPIC_API_KEY"] = api_key

        # Temporarily override model config
        import manufacturing_agents.config as cfg
        orig_orch = cfg.ORCHESTRATOR_MODEL
        orig_sim = cfg.SIMULATION_MODEL
        cfg.ORCHESTRATOR_MODEL = "claude-haiku-4-5-20251001"
        cfg.SIMULATION_MODEL = "claude-haiku-4-5-20251001"

        try:
            from manufacturing_agents.api import run_analysis

            request = (
                "Analyze this manufacturing line. Calculate optimal buffer sizes, "
                "determine headcount, identify the bottleneck, run simulation, "
                "and validate results. Use M/M/1/K with 1% blocking target."
            )
            analysis = run_analysis(api_key, request, scenario, progress_callback=None)

            result.predicted_buffers = analysis.buffer_sizes
            result.predicted_utilizations = analysis.station_utilizations
            result.predicted_throughput = analysis.throughput or 0.0
            result.predicted_bottleneck = analysis.bottleneck_station or ""

            metrics = analysis.orchestrator_metrics or {}
            result.api_calls = metrics.get("total_api_calls", metrics.get("api_calls", 0))
            result.input_tokens = metrics.get("total_input_tokens", metrics.get("input_tokens", 0))
            result.output_tokens = metrics.get("total_output_tokens", metrics.get("output_tokens", 0))
            result.total_tokens = result.input_tokens + result.output_tokens
            result.tool_calls = metrics.get("total_tool_calls", metrics.get("tool_calls", 0))
        finally:
            cfg.ORCHESTRATOR_MODEL = orig_orch
            cfg.SIMULATION_MODEL = orig_sim

        _compare_with_ground_truth(result, gt)
    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = gt
    return result


def _run_fixed_pipeline(scenario: dict, gt: dict, api_key: str) -> ScenarioResult:
    """A5: Fixed pipeline — no orchestrator LLM, agents called in fixed order."""
    result = ScenarioResult(
        scenario_id=scenario["scenario_id"],
        scenario_name=scenario["name"],
        method="A5_fixed_pipeline",
    )
    t0 = time.time()
    try:
        os.environ["ANTHROPIC_API_KEY"] = api_key

        total_api = 0
        total_in = 0
        total_out = 0
        total_tools = 0

        # Step 1: Buffer agent
        from manufacturing_agents.agents.buffer_sizing import BufferSizingAgent
        buffer_agent = BufferSizingAgent()
        buffer_response = buffer_agent.analyze(scenario)
        bm = buffer_agent.get_metrics()
        total_api += bm["api_calls"]
        total_in += bm["input_tokens"]
        total_out += bm["output_tokens"]
        total_tools += bm["tool_calls"]

        # Step 2: Headcount agent
        from manufacturing_agents.agents.headcount_planning import HeadcountPlanningAgent
        hc_agent = HeadcountPlanningAgent()
        hc_response = hc_agent.analyze(scenario)
        hm = hc_agent.get_metrics()
        total_api += hm["api_calls"]
        total_in += hm["input_tokens"]
        total_out += hm["output_tokens"]
        total_tools += hm["tool_calls"]

        # Step 3: Simulation agent
        from manufacturing_agents.agents.simulation import SimulationAgent
        sim_agent = SimulationAgent()
        sim_response = sim_agent.analyze(scenario)
        sm = sim_agent.get_metrics()
        total_api += sm["api_calls"]
        total_in += sm["input_tokens"]
        total_out += sm["output_tokens"]
        total_tools += sm["tool_calls"]

        # Use direct tools for structured comparison (same as multi_agent)
        buffer_data = _run_buffer_analysis(scenario)
        sim_data = _run_simulation_analysis(scenario, buffer_data["buffer_sizes"])

        result.predicted_buffers = buffer_data["buffer_sizes"]
        result.predicted_utilizations = sim_data["station_utilizations"]
        result.predicted_throughput = sim_data.get("throughput", 0.0)
        result.predicted_bottleneck = sim_data.get("bottleneck_station", "")

        result.api_calls = total_api
        result.input_tokens = total_in
        result.output_tokens = total_out
        result.total_tokens = total_in + total_out
        result.tool_calls = total_tools

        _compare_with_ground_truth(result, gt)
    except Exception as e:
        result.error_message = str(e)

    result.execution_time_seconds = time.time() - t0
    result.ground_truth = gt
    return result


# ─── Ablation variants ───────────────────────────────────────────────────────

ABLATION_VARIANTS = {
    "A1_full_system": _run_full_system,
    "A2_no_validation": _run_without_validation,
    "A3_no_simulation": _run_without_simulation,
    "A4_all_haiku": _run_all_haiku,
    "A5_fixed_pipeline": _run_fixed_pipeline,
}

VARIANT_DESCRIPTIONS = {
    "A1_full_system": "Full system (control)",
    "A2_no_validation": "Without validation agent",
    "A3_no_simulation": "Analytical only (no simulation)",
    "A4_all_haiku": "All Haiku models (cheapest)",
    "A5_fixed_pipeline": "Fixed pipeline (no orchestrator LLM)",
}


def run_ablation(
    api_key: str,
    scenario_ids: list[str] | None = None,
    variants: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, BenchmarkReport]:
    """Run the ablation study."""
    if variants is None:
        variants = list(ABLATION_VARIANTS.keys())

    scenarios = load_scenarios(scenario_ids)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if verbose:
        print(f"Ablation study: {len(scenarios)} scenarios x {len(variants)} variants")
        print()

    # Compute ground truth
    ground_truths = {}
    for sc in scenarios:
        gt = compute_ground_truth(sc)
        ground_truths[sc["scenario_id"]] = gt

    reports = {}
    for variant in variants:
        runner = ABLATION_VARIANTS[variant]
        report = BenchmarkReport(method=variant, timestamp=timestamp)

        if verbose:
            print(f"{'='*60}")
            print(f"Variant: {variant} -- {VARIANT_DESCRIPTIONS[variant]}")
            print(f"{'='*60}")

        for sc in scenarios:
            gt = ground_truths[sc["scenario_id"]]
            if verbose:
                print(f"  {sc['scenario_id']}: {sc['name']}...", end=" ", flush=True)

            sr = runner(sc, gt, api_key)
            report.scenario_results.append(sr)

            if verbose:
                status = "PASS" if sr.bottleneck_correct else "FAIL"
                print(f"bn={status} buf={sr.buffer_accuracy_pct:.0f}% "
                      f"t={sr.execution_time_seconds:.1f}s "
                      f"tok={sr.total_tokens:,}")
                if sr.error_message:
                    print(f"    ERROR: {sr.error_message[:100]}")

        filepath = report.save(RESULTS_DIR)
        reports[variant] = report

        if verbose:
            print()
            print(report.summary_table())
            print(f"\nSaved: {filepath}")
            print()

    # Comparison table
    if verbose and len(reports) > 1:
        print("\n" + "=" * 70)
        print("ABLATION COMPARISON")
        print("=" * 70)
        print(f"{'Variant':<22} {'Description':<30} {'BN%':>5} {'Buf%':>6} {'Tokens':>9} {'Time':>7}")
        print("-" * 80)
        for v, r in reports.items():
            print(
                f"{v:<22} {VARIANT_DESCRIPTIONS[v]:<30} "
                f"{r.bottleneck_accuracy:>4.0f}% "
                f"{r.avg_buffer_accuracy:>5.1f}% "
                f"{r.avg_tokens:>9,.0f} "
                f"{r.avg_time:>6.1f}s"
            )

    return reports


def main():
    parser = argparse.ArgumentParser(description="Run ablation study")
    parser.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY", ""))
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--variants", nargs="*", default=None)
    args = parser.parse_args()

    if not args.api_key:
        print("ERROR: Set ANTHROPIC_API_KEY in .env or pass --api-key")
        return

    run_ablation(
        api_key=args.api_key,
        scenario_ids=args.scenarios,
        variants=args.variants,
    )


if __name__ == "__main__":
    main()
