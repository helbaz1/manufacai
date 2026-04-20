"""Replicated benchmark runs with confidence intervals.

Runs each method N times per scenario to measure LLM non-determinism
and produce statistically rigorous results for the paper.

Usage:
    python -m manufacturing_agents.evaluation.replications --runs 5 --scenarios S1 S3
    python -m manufacturing_agents.evaluation.replications --runs 10 --methods multi_agent single_agent
"""

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv(override=True)

from manufacturing_agents.evaluation.benchmark import (
    load_scenarios,
    compute_ground_truth,
    evaluate_direct_tools,
    evaluate_multi_agent,
    evaluate_no_tools,
    evaluate_single_agent,
    RESULTS_DIR,
)


# ── Statistics helpers ───────────────────────────────────────────────────────

def mean(xs):
    return sum(xs) / len(xs) if xs else 0.0

def std(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))

def ci_95(xs):
    """95% confidence interval using t-distribution approximation."""
    n = len(xs)
    if n < 2:
        m = mean(xs)
        return m, m, 0.0
    m = mean(xs)
    s = std(xs)
    # t-critical for 95% CI (approximate for small samples)
    t_crit = {2: 12.71, 3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57,
              7: 2.45, 8: 2.36, 9: 2.31, 10: 2.26, 15: 2.14, 20: 2.09}
    t = t_crit.get(n, 1.96)  # fall back to z for large n
    margin = t * s / math.sqrt(n)
    return m, margin, s


@dataclass
class ReplicationResult:
    """Aggregated result from N replications of one method on one scenario."""
    scenario_id: str
    scenario_name: str
    method: str
    num_runs: int

    # Accuracy (mean +/- CI)
    bottleneck_accuracy_pct: float = 0.0  # % of runs with correct bottleneck
    buffer_accuracy_mean: float = 0.0
    buffer_accuracy_ci: float = 0.0
    buffer_accuracy_std: float = 0.0

    # Utilization MAE
    util_mae_mean: float = 0.0
    util_mae_ci: float = 0.0

    # Tokens
    tokens_mean: float = 0.0
    tokens_ci: float = 0.0
    tokens_std: float = 0.0

    # Time
    time_mean: float = 0.0
    time_ci: float = 0.0
    time_std: float = 0.0

    # API/Tool calls
    api_calls_mean: float = 0.0
    tool_calls_mean: float = 0.0

    # Per-run raw data
    per_run: list = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


@dataclass
class ScalabilityResult:
    """Result from scalability experiment (varying number of stations)."""
    num_stations: int
    scenario_id: str
    method: str
    num_runs: int

    tokens_mean: float = 0.0
    tokens_ci: float = 0.0
    time_mean: float = 0.0
    time_ci: float = 0.0
    buffer_accuracy_mean: float = 0.0

    def to_dict(self):
        return asdict(self)


# ── Replication runner ───────────────────────────────────────────────────────

def run_replications(
    api_key: str,
    num_runs: int = 5,
    scenario_ids: list[str] | None = None,
    methods: list[str] | None = None,
    verbose: bool = True,
) -> dict:
    """Run N replications of each method x scenario combination.

    Returns dict with:
      - replications: list of ReplicationResult dicts
      - summary: formatted summary table
      - metadata: run configuration
    """
    if methods is None:
        methods = ["multi_agent", "single_agent", "no_tools"]

    # direct_tools is deterministic — only needs 1 run
    run_direct = "direct_tools" in methods
    llm_methods = [m for m in methods if m != "direct_tools"]

    scenarios = load_scenarios(scenario_ids)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if verbose:
        total_runs = len(scenarios) * (len(llm_methods) * num_runs + (1 if run_direct else 0))
        print(f"Replication study: {len(scenarios)} scenarios x {len(methods)} methods x {num_runs} runs")
        print(f"Total evaluations: {total_runs}")
        print(f"Methods: {methods}")
        print(f"Scenarios: {[s['scenario_id'] for s in scenarios]}")
        print()

    # Compute ground truth
    ground_truths = {}
    for sc in scenarios:
        gt = compute_ground_truth(sc)
        ground_truths[sc["scenario_id"]] = gt

    all_results = []

    # ── Direct tools (deterministic, 1 run) ──────────────────────────────
    if run_direct:
        for sc in scenarios:
            gt = ground_truths[sc["scenario_id"]]
            sr = evaluate_direct_tools(sc, gt)
            rep = ReplicationResult(
                scenario_id=sc["scenario_id"],
                scenario_name=sc["name"],
                method="direct_tools",
                num_runs=1,
                bottleneck_accuracy_pct=100.0 if sr.bottleneck_correct else 0.0,
                buffer_accuracy_mean=sr.buffer_accuracy_pct,
                buffer_accuracy_ci=0.0,
                time_mean=sr.execution_time_seconds,
                time_ci=0.0,
                per_run=[sr.to_dict()],
            )
            all_results.append(rep)
            if verbose:
                print(f"  direct_tools x {sc['scenario_id']}: "
                      f"buf={sr.buffer_accuracy_pct:.0f}% time={sr.execution_time_seconds:.1f}s "
                      f"(deterministic, 1 run)")

    # ── LLM methods (N runs each) ────────────────────────────────────────
    eval_funcs = {
        "multi_agent": evaluate_multi_agent,
        "single_agent": evaluate_single_agent,
        "no_tools": evaluate_no_tools,
    }

    for method in llm_methods:
        eval_fn = eval_funcs[method]

        if verbose:
            print(f"\n{'='*60}")
            print(f"Method: {method} ({num_runs} replications)")
            print(f"{'='*60}")

        for sc in scenarios:
            gt = ground_truths[sc["scenario_id"]]

            buf_accs = []
            util_maes = []
            tokens_list = []
            times_list = []
            api_calls_list = []
            tool_calls_list = []
            bn_correct_count = 0
            per_run_data = []

            for run_i in range(num_runs):
                if verbose:
                    print(f"  {sc['scenario_id']} run {run_i+1}/{num_runs}...", end=" ", flush=True)

                sr = eval_fn(sc, gt, api_key)

                buf_accs.append(sr.buffer_accuracy_pct)
                util_maes.append(sr.utilization_mae)
                tokens_list.append(sr.total_tokens)
                times_list.append(sr.execution_time_seconds)
                api_calls_list.append(sr.api_calls)
                tool_calls_list.append(sr.tool_calls)
                if sr.bottleneck_correct:
                    bn_correct_count += 1
                per_run_data.append(sr.to_dict())

                if verbose:
                    status = "PASS" if sr.bottleneck_correct else "FAIL"
                    print(f"bn={status} buf={sr.buffer_accuracy_pct:.0f}% "
                          f"tok={sr.total_tokens:,} t={sr.execution_time_seconds:.1f}s")

            # Compute statistics
            buf_m, buf_ci, buf_s = ci_95(buf_accs)
            util_m, util_ci, _ = ci_95(util_maes)
            tok_m, tok_ci, tok_s = ci_95(tokens_list)
            time_m, time_ci, time_s = ci_95(times_list)

            rep = ReplicationResult(
                scenario_id=sc["scenario_id"],
                scenario_name=sc["name"],
                method=method,
                num_runs=num_runs,
                bottleneck_accuracy_pct=(bn_correct_count / num_runs) * 100,
                buffer_accuracy_mean=buf_m,
                buffer_accuracy_ci=buf_ci,
                buffer_accuracy_std=buf_s,
                util_mae_mean=util_m,
                util_mae_ci=util_ci,
                tokens_mean=tok_m,
                tokens_ci=tok_ci,
                tokens_std=tok_s,
                time_mean=time_m,
                time_ci=time_ci,
                time_std=time_s,
                api_calls_mean=mean(api_calls_list),
                tool_calls_mean=mean(tool_calls_list),
                per_run=per_run_data,
            )
            all_results.append(rep)

            if verbose:
                print(f"  --> {sc['scenario_id']} summary: "
                      f"BN={rep.bottleneck_accuracy_pct:.0f}% "
                      f"Buf={buf_m:.1f}%+/-{buf_ci:.1f} "
                      f"Tok={tok_m:,.0f}+/-{tok_ci:,.0f} "
                      f"Time={time_m:.1f}s+/-{time_ci:.1f}")

    # ── Save results ─────────────────────────────────────────────────────
    output = {
        "timestamp": timestamp,
        "num_runs": num_runs,
        "methods": methods,
        "scenario_ids": [s["scenario_id"] for s in scenarios],
        "replications": [r.to_dict() for r in all_results],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    filepath = RESULTS_DIR / f"replications_{num_runs}runs_{timestamp}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    if verbose:
        print(f"\nSaved to: {filepath}")
        _print_summary(all_results)

    return output


def _print_summary(results: list[ReplicationResult]):
    """Print formatted summary table."""
    print("\n" + "=" * 90)
    print("REPLICATION STUDY RESULTS (95% Confidence Intervals)")
    print("=" * 90)
    print(f"{'Method':<16} {'Scenario':<6} {'N':>3} {'BN%':>5} "
          f"{'Buffer Acc%':>14} {'Tokens':>16} {'Time (s)':>14}")
    print("-" * 90)

    for r in results:
        buf_str = f"{r.buffer_accuracy_mean:.1f}+/-{r.buffer_accuracy_ci:.1f}"
        tok_str = f"{r.tokens_mean:,.0f}+/-{r.tokens_ci:,.0f}"
        time_str = f"{r.time_mean:.1f}+/-{r.time_ci:.1f}"
        print(f"{r.method:<16} {r.scenario_id:<6} {r.num_runs:>3} "
              f"{r.bottleneck_accuracy_pct:>4.0f}% "
              f"{buf_str:>14} {tok_str:>16} {time_str:>14}")

    print("=" * 90)


# ── Scalability experiment ───────────────────────────────────────────────────

def run_scalability(
    api_key: str,
    num_runs: int = 3,
    verbose: bool = True,
) -> dict:
    """Measure how cost/time scale with number of stations.

    Uses scenarios S1 (3 stations), S4 (4 stations), S2 (5 stations),
    S6 (8 stations) to show scaling behavior.
    """
    # Map scenario to station count
    scaling_scenarios = [
        ("S1", 3),  # 3-Station Balanced
        ("S4", 4),  # 4-Station High Variability
        ("S2", 5),  # 5-Station Parallel
        ("S6", 8),  # 8-Station Large
    ]

    methods = ["multi_agent", "direct_tools"]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if verbose:
        print(f"Scalability study: {len(scaling_scenarios)} sizes x {len(methods)} methods x {num_runs} runs")
        print()

    all_results = []

    for sid, n_stations in scaling_scenarios:
        scenarios = load_scenarios([sid])
        if not scenarios:
            if verbose:
                print(f"  Scenario {sid} not found, skipping.")
            continue
        sc = scenarios[0]
        gt = compute_ground_truth(sc)

        for method in methods:
            runs_for_method = 1 if method == "direct_tools" else num_runs

            tokens_list = []
            times_list = []
            buf_accs = []

            for run_i in range(runs_for_method):
                if verbose:
                    print(f"  {sid} ({n_stations} stations) {method} run {run_i+1}/{runs_for_method}...",
                          end=" ", flush=True)

                if method == "direct_tools":
                    sr = evaluate_direct_tools(sc, gt)
                elif method == "multi_agent":
                    sr = evaluate_multi_agent(sc, gt, api_key)
                else:
                    continue

                tokens_list.append(sr.total_tokens)
                times_list.append(sr.execution_time_seconds)
                buf_accs.append(sr.buffer_accuracy_pct)

                if verbose:
                    print(f"tok={sr.total_tokens:,} t={sr.execution_time_seconds:.1f}s "
                          f"buf={sr.buffer_accuracy_pct:.0f}%")

            tok_m, tok_ci, _ = ci_95(tokens_list)
            time_m, time_ci, _ = ci_95(times_list)

            result = ScalabilityResult(
                num_stations=n_stations,
                scenario_id=sid,
                method=method,
                num_runs=runs_for_method,
                tokens_mean=tok_m,
                tokens_ci=tok_ci,
                time_mean=time_m,
                time_ci=time_ci,
                buffer_accuracy_mean=mean(buf_accs),
            )
            all_results.append(result)

    # Save
    output = {
        "timestamp": timestamp,
        "num_runs": num_runs,
        "scalability": [r.to_dict() for r in all_results],
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    filepath = RESULTS_DIR / f"scalability_{num_runs}runs_{timestamp}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, default=str)

    if verbose:
        print(f"\nSaved to: {filepath}")
        print("\n" + "=" * 70)
        print("SCALABILITY RESULTS")
        print("=" * 70)
        print(f"{'Stations':>8} {'Method':<16} {'Tokens':>14} {'Time (s)':>14} {'Buf%':>6}")
        print("-" * 70)
        for r in all_results:
            tok_str = f"{r.tokens_mean:,.0f}+/-{r.tokens_ci:,.0f}"
            time_str = f"{r.time_mean:.1f}+/-{r.time_ci:.1f}"
            print(f"{r.num_stations:>8} {r.method:<16} {tok_str:>14} {time_str:>14} "
                  f"{r.buffer_accuracy_mean:>5.0f}%")

    return output


# ── CLI ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run replicated benchmarks with confidence intervals")
    parser.add_argument("--runs", type=int, default=5, help="Number of replications (default: 5)")
    parser.add_argument("--scenarios", nargs="*", default=None, help="Scenario IDs (e.g., S1 S3)")
    parser.add_argument("--methods", nargs="*", default=None,
                        help="Methods to test (multi_agent, single_agent, no_tools, direct_tools)")
    parser.add_argument("--scalability", action="store_true", help="Run scalability experiment instead")
    parser.add_argument("--api-key", default=os.environ.get("ANTHROPIC_API_KEY", ""))

    args = parser.parse_args()

    if not args.api_key:
        print("Error: No API key. Set ANTHROPIC_API_KEY or use --api-key")
        return

    if args.scalability:
        run_scalability(api_key=args.api_key, num_runs=args.runs)
    else:
        run_replications(
            api_key=args.api_key,
            num_runs=args.runs,
            scenario_ids=args.scenarios,
            methods=args.methods,
        )


if __name__ == "__main__":
    main()
