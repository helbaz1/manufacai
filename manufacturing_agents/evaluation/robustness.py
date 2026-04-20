"""Robustness Experiment: Accuracy Degradation Under Noise and Uncertainty.

This experiment evaluates all four system configurations (multi-agent, single-agent,
rule-based, no-tools) across six noise scenarios (N1–N6), measuring how accuracy
degrades as environmental uncertainty increases.

Key contributions for the paper:
1. Demonstrates that multi-agent maintains accuracy under noise where others fail
2. Quantifies the value of LLM over rule-based under ambiguous/noisy conditions
3. Generates data for the degradation curves (Figure: Accuracy vs. Noise Level)
4. Measures decision variance across multiple runs per noise scenario

Usage:
    python -m manufacturing_agents.evaluation.robustness --api-key sk-ant-...
    python -m manufacturing_agents.evaluation.robustness --replications 10
    python -m manufacturing_agents.evaluation.robustness --scenarios N1 N3 N5
"""

import argparse
import json
import os
import time
import statistics
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
load_dotenv(override=True)

from manufacturing_agents.evaluation.benchmark import (
    compute_ground_truth,
    evaluate_multi_agent,
    evaluate_single_agent,
    evaluate_no_tools,
    evaluate_direct_tools,
    ScenarioResult,
)
from manufacturing_agents.evaluation.rule_based_pipeline import (
    evaluate_rule_based,
    run_rule_based_benchmark,
)

SCENARIOS_DIR = Path(__file__).parent / "scenarios"
RESULTS_DIR = Path(__file__).parent / "results"

# Noise scenario metadata — used for degradation curve x-axis ordering
NOISE_SCENARIO_META = {
    "N1": {"noise_level": 1, "noise_type": "cv_03", "label": "CV=0.3"},
    "N2": {"noise_level": 2, "noise_type": "cv_05", "label": "CV=0.5"},
    "N3": {"noise_level": 2, "noise_type": "breakdowns", "label": "Breakdowns\n(MTBF=50h)"},
    "N4": {"noise_level": 2, "noise_type": "quality", "label": "Quality\nLoss (Q≈0.95)"},
    "N5": {"noise_level": 3, "noise_type": "combined", "label": "Combined\nNoise"},
    "N6": {"noise_level": 3, "noise_type": "near_cap_noisy", "label": "Near-Cap\n+Noise"},
    # Also include clean baselines for the x-axis
    "S1": {"noise_level": 0, "noise_type": "clean_cv01", "label": "Clean\n(CV=0.1)"},
    "S5": {"noise_level": 2, "noise_type": "near_capacity", "label": "Near-Cap\n(Clean)"},
}


@dataclass
class RobustnessRunResult:
    """Result of one replication of one method on one noise scenario."""
    scenario_id: str
    method: str
    replication: int
    buffer_accuracy_pct: float
    bottleneck_correct: bool
    execution_time_seconds: float
    total_tokens: int
    tool_calls: int
    api_calls: int
    error_message: str = ""
    noise_level: int = 0
    noise_type: str = ""


@dataclass
class RobustnessReport:
    """Aggregated robustness results for one method across all noise scenarios."""
    method: str
    timestamp: str
    scenario_results: list = field(default_factory=list)  # list of dicts

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "timestamp": self.timestamp,
            "experiment": "robustness",
            "num_runs": len(self.scenario_results),
            "scenario_results": self.scenario_results,
        }

    def save(self, output_dir: Optional[Path] = None) -> Path:
        out = output_dir or RESULTS_DIR
        out.mkdir(parents=True, exist_ok=True)
        ts = self.timestamp.replace(":", "").replace(" ", "_")
        filepath = out / f"robustness_{self.method}_{ts}.json"
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)
        print(f"  Saved: {filepath}")
        return filepath


def load_noise_scenarios(scenario_ids: Optional[list] = None) -> list[dict]:
    """Load noise scenario JSON files from the scenarios directory."""
    scenarios = []
    # Look for both N-prefix and S-prefix files
    for path in sorted(SCENARIOS_DIR.glob("scenario_*.json")):
        with open(path) as f:
            cfg = json.load(f)
        sid = cfg["scenario_id"]
        if scenario_ids is None or sid in scenario_ids:
            if scenario_ids is not None or sid.startswith("N"):
                scenarios.append(cfg)
    return scenarios


def compute_variance_stats(values: list[float]) -> dict:
    """Compute mean, std, variance, and 95% CI for a list of values."""
    if not values:
        return {"mean": 0, "std": 0, "variance": 0, "ci_95": 0, "n": 0}
    n = len(values)
    mean = statistics.mean(values)
    if n < 2:
        return {"mean": mean, "std": 0, "variance": 0, "ci_95": 0, "n": n}
    std = statistics.stdev(values)
    variance = statistics.variance(values)
    # 95% CI using t-distribution approximation (t ≈ 2.0 for n≥5)
    t_crit = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57,
              10: 2.23, 20: 2.09, 30: 2.04}.get(n - 1, 2.0)
    ci_95 = t_crit * std / (n ** 0.5)
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "variance": round(variance, 4),
        "ci_95": round(ci_95, 4),
        "n": n,
        "values": values,
    }


def run_robustness_experiment(
    api_key: str,
    scenario_ids: Optional[list] = None,
    replications: int = 10,
    methods: Optional[list] = None,
    verbose: bool = True,
) -> dict:
    """Run the full robustness experiment.

    Args:
        api_key: Anthropic API key.
        scenario_ids: List of scenario IDs to test. Default: all N-scenarios.
        replications: Number of replications per scenario per method.
        methods: Methods to evaluate. Default: all four.
        verbose: Print progress.

    Returns:
        Dict with all results, aggregated by method and scenario.
    """
    if methods is None:
        methods = ["multi_agent", "single_agent", "rule_based", "no_tools"]

    # Default: test all noise scenarios + S1 (clean baseline for comparison)
    if scenario_ids is None:
        scenario_ids = ["S1", "N1", "N2", "N3", "N4", "N5", "N6"]

    scenarios = load_noise_scenarios(scenario_ids)
    # Also try to load clean scenarios (S1, S5) if specified
    if not scenarios or len(scenarios) < len(scenario_ids):
        from manufacturing_agents.evaluation.benchmark import load_scenarios
        clean = load_scenarios(scenario_ids)
        existing_ids = {s["scenario_id"] for s in scenarios}
        for s in clean:
            if s["scenario_id"] not in existing_ids:
                scenarios.append(s)

    if verbose:
        print(f"\n{'='*60}")
        print(f"ROBUSTNESS EXPERIMENT")
        print(f"Scenarios: {[s['scenario_id'] for s in scenarios]}")
        print(f"Methods: {methods}")
        print(f"Replications: {replications}")
        print(f"{'='*60}\n")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # ── Pre-compute ground truths ─────────────────────────────────────────────
    ground_truths = {}
    for scenario in scenarios:
        sid = scenario["scenario_id"]
        if verbose:
            print(f"Computing ground truth for {sid}...")
        ground_truths[sid] = compute_ground_truth(scenario)

    # ── All results storage ───────────────────────────────────────────────────
    # Structure: {method: {scenario_id: [run_results]}}
    all_results = {m: {s["scenario_id"]: [] for s in scenarios} for m in methods}

    # ── Run experiments ───────────────────────────────────────────────────────
    for scenario in scenarios:
        sid = scenario["scenario_id"]
        gt = ground_truths[sid]
        noise_meta = NOISE_SCENARIO_META.get(sid, {})

        if verbose:
            print(f"\n--- Scenario {sid}: {scenario['name']} ---")

        for rep in range(1, replications + 1):
            if verbose:
                print(f"  Replication {rep}/{replications}")

            for method in methods:
                if verbose:
                    print(f"    [{method}]", end=" ", flush=True)

                try:
                    if method == "multi_agent":
                        r = evaluate_multi_agent(scenario, gt, api_key)
                        result_dict = r.to_dict() if hasattr(r, "to_dict") else asdict(r)
                    elif method == "single_agent":
                        r = evaluate_single_agent(scenario, gt, api_key)
                        result_dict = r.to_dict() if hasattr(r, "to_dict") else asdict(r)
                    elif method == "no_tools":
                        r = evaluate_no_tools(scenario, gt, api_key)
                        result_dict = r.to_dict() if hasattr(r, "to_dict") else asdict(r)
                    elif method == "rule_based":
                        result_dict = evaluate_rule_based(scenario, gt, "full analysis")
                    else:
                        continue

                    result_dict["replication"] = rep
                    result_dict["noise_level"] = noise_meta.get("noise_level", 0)
                    result_dict["noise_type"] = noise_meta.get("noise_type", "unknown")
                    all_results[method][sid].append(result_dict)

                    acc = result_dict.get("buffer_accuracy_pct", 0)
                    t = result_dict.get("execution_time_seconds", 0)
                    if verbose:
                        print(f"acc={acc:.1f}%  t={t:.1f}s")

                except Exception as e:
                    if verbose:
                        print(f"ERROR: {e}")
                    all_results[method][sid].append({
                        "scenario_id": sid,
                        "method": method,
                        "replication": rep,
                        "buffer_accuracy_pct": 0.0,
                        "bottleneck_correct": False,
                        "execution_time_seconds": 0.0,
                        "total_tokens": 0,
                        "tool_calls": 0,
                        "api_calls": 0,
                        "error_message": str(e),
                        "noise_level": noise_meta.get("noise_level", 0),
                        "noise_type": noise_meta.get("noise_type", "unknown"),
                    })

    # ── Aggregate results ─────────────────────────────────────────────────────
    aggregated = {}
    for method in methods:
        aggregated[method] = {}
        for scenario in scenarios:
            sid = scenario["scenario_id"]
            runs = all_results[method][sid]

            accs = [r.get("buffer_accuracy_pct", 0) for r in runs]
            times = [r.get("execution_time_seconds", 0) for r in runs]
            tokens = [r.get("total_tokens", 0) for r in runs]
            bn_correct = [r.get("bottleneck_correct", False) for r in runs]

            aggregated[method][sid] = {
                "scenario_name": scenario["name"],
                "noise_level": NOISE_SCENARIO_META.get(sid, {}).get("noise_level", 0),
                "noise_type": NOISE_SCENARIO_META.get(sid, {}).get("noise_type", ""),
                "noise_label": NOISE_SCENARIO_META.get(sid, {}).get("label", sid),
                "buffer_accuracy": compute_variance_stats(accs),
                "execution_time": compute_variance_stats(times),
                "total_tokens": compute_variance_stats(tokens),
                "bottleneck_accuracy_pct": sum(bn_correct) / len(bn_correct) * 100 if bn_correct else 0,
                "decision_variance": round(
                    statistics.variance(accs) if len(accs) >= 2 else 0, 4
                ),
                "n_replications": len(runs),
            }

    # ── Save results ──────────────────────────────────────────────────────────
    final_output = {
        "experiment": "robustness",
        "timestamp": timestamp,
        "methods": methods,
        "scenario_ids": [s["scenario_id"] for s in scenarios],
        "replications": replications,
        "aggregated": aggregated,
        "raw": all_results,
    }

    out_path = RESULTS_DIR / f"robustness_all_{timestamp}.json"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(final_output, f, indent=2, default=str)

    if verbose:
        print(f"\n{'='*60}")
        print(f"ROBUSTNESS RESULTS SUMMARY")
        print(f"{'='*60}")
        _print_summary_table(aggregated, scenarios)
        print(f"\nResults saved to: {out_path}")

    return final_output


def _print_summary_table(aggregated: dict, scenarios: list) -> None:
    """Print a compact summary table."""
    methods = list(aggregated.keys())
    header = f"{'Scenario':<8} {'Noise':<12}"
    for m in methods:
        short = m.replace("_", " ")[:10]
        header += f" {short:>12}"
    print(header)
    print("-" * (20 + 13 * len(methods)))

    for scenario in scenarios:
        sid = scenario["scenario_id"]
        noise_label = NOISE_SCENARIO_META.get(sid, {}).get("label", sid).replace("\n", " ")
        row = f"{sid:<8} {noise_label:<12}"
        for m in methods:
            acc_stats = aggregated[m][sid]["buffer_accuracy"]
            mean = acc_stats.get("mean", 0)
            ci = acc_stats.get("ci_95", 0)
            row += f" {mean:>7.1f}±{ci:<4.1f}"
        print(row)


# ── Decision Variance Analysis ────────────────────────────────────────────────

def compute_decision_variance_matrix(
    all_results: dict,
    methods: list,
    scenarios: list,
) -> dict:
    """Compute decision variance matrix for paper heatmap figure.

    Decision variance: variance in buffer accuracy across replications.
    High variance = system behaves inconsistently for identical inputs.
    Low variance = deterministic/reliable behavior.

    Returns:
        Dict suitable for seaborn heatmap plotting.
    """
    matrix = {}
    for method in methods:
        matrix[method] = {}
        for scenario in scenarios:
            sid = scenario["scenario_id"]
            runs = all_results.get(method, {}).get(sid, [])
            accs = [r.get("buffer_accuracy_pct", 0) for r in runs]
            if len(accs) >= 2:
                matrix[method][sid] = round(statistics.variance(accs), 2)
            else:
                matrix[method][sid] = 0.0
    return matrix


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run robustness experiment")
    parser.add_argument("--api-key", type=str, default=os.getenv("ANTHROPIC_API_KEY"))
    parser.add_argument(
        "--scenarios", nargs="+",
        default=["S1", "N1", "N2", "N3", "N4", "N5", "N6"],
        help="Scenario IDs to test",
    )
    parser.add_argument(
        "--replications", type=int, default=10,
        help="Number of replications per scenario per method (default: 10)",
    )
    parser.add_argument(
        "--methods", nargs="+",
        default=["multi_agent", "single_agent", "rule_based", "no_tools"],
        help="Methods to evaluate",
    )
    parser.add_argument("--quiet", action="store_true", help="Suppress progress output")
    args = parser.parse_args()

    if not args.api_key:
        raise ValueError("API key required: --api-key or ANTHROPIC_API_KEY env var")

    run_robustness_experiment(
        api_key=args.api_key,
        scenario_ids=args.scenarios,
        replications=args.replications,
        methods=args.methods,
        verbose=not args.quiet,
    )


if __name__ == "__main__":
    main()
