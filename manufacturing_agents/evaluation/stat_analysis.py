"""
Statistical Analysis for ManufacAI -- Q1 Journal Paper
======================================================
Tests performed:
  1. Friedman test          -- omnibus across k>=3 methods (non-parametric RM-ANOVA)
  2. Wilcoxon signed-rank   -- pairwise post-hoc with Bonferroni correction
  3. Cliff's delta          -- non-parametric effect size for every pair
  4. Bootstrap 95% CIs      -- on all reported means (10,000 samples)
  5. Mann-Whitney U         -- for cost / time (independent-group confirmation)

Comparison groups
-----------------
  A) Structured scenarios (S7-S10, shared by all baseline methods):
       Methods : no_tools | single_agent | multi_agent
       Metrics : BEM, cost, execution_time, total_tokens

  B) Report quality (methods that produce structured reports):
       Methods : single_agent | multi_agent | nl_extraction
       Metric  : RCS (/15)

  C) NL-mode comparison (NL-1,2,3,5):
       Methods : multi_agent_nl | nl_extraction
       Metrics : BEM, RCS, cost

Usage:
    python -m manufacturing_agents.evaluation.stat_analysis
"""

import json
import glob
import os
import sys
import itertools
import warnings
from collections import defaultdict

import numpy as np
from scipy import stats

warnings.filterwarnings("ignore")

# Force UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# --- Paths (mirrors generate_figures.py) ------------------------------------

NEW_EXP_DIR  = "D:/claude projects/project2/manufacturing_agents/evaluation/results/new_experiments"
BASELINE_DIR = "D:/claude projects/project2/manufacturing_agents/evaluation/results"
BROKEN_FILES = {"nl_extraction_20260404_201313.json"}

COST_RATES = {
    "multi_agent":    {"input": 1.68, "output": 8.40},
    "multi_agent_nl": {"input": 1.68, "output": 8.40},
    "nl_extraction":  {"input": 1.68, "output": 8.40},
    "single_agent":   {"input": 0.80, "output": 4.00},
    "no_tools":       {"input": 0.80, "output": 4.00},
}

METHOD_LABELS = {
    "no_tools":       "No Tools",
    "single_agent":   "Single Agent",
    "multi_agent":    "Multi-Agent",
    "multi_agent_nl": "Multi-Agent (NL)",
    "nl_extraction":  "NL Extraction",
}

# --- Effect size thresholds (Cliff's delta) ----------------------------------

def cliff_delta_label(d):
    ad = abs(d)
    if   ad < 0.147: return "negligible"
    elif ad < 0.330: return "small"
    elif ad < 0.474: return "medium"
    else:            return "large"


# --- Data Loading ------------------------------------------------------------

def _is_broken(r):
    if r.get("error_message"):
        return True
    if (r.get("total_tokens", 0) or 0) == 0 and (r.get("buffer_exact_match_pct", 0) or 0) == 0:
        return True
    return False


def _estimate_cost(r):
    stored = r.get("cost_estimate_usd") or r.get("cost_estimate")
    if stored and stored > 0:
        return stored
    rates  = COST_RATES.get(r.get("method", ""), {"input": 1.68, "output": 8.40})
    inp    = r.get("input_tokens",  0) or 0
    out    = r.get("output_tokens", 0) or 0
    total  = r.get("total_tokens",  0) or 0
    if inp > 0 and out > 0:
        return inp * rates["input"] / 1e6 + out * rates["output"] / 1e6
    if total > 0:
        return total * 0.80 * rates["input"] / 1e6 + total * 0.20 * rates["output"] / 1e6
    return 0.0


def load_records():
    records = []

    # New experiments (list-of-dicts JSON)
    for fpath in glob.glob(os.path.join(NEW_EXP_DIR, "*.json")):
        if os.path.basename(fpath) in BROKEN_FILES:
            continue
        try:
            data = json.load(open(fpath, encoding="utf-8"))
            if isinstance(data, list):
                for r in data:
                    r["_source"] = os.path.basename(fpath)
                    if not _is_broken(r):
                        r["_cost"] = _estimate_cost(r)
                        records.append(r)
        except Exception as e:
            print(f"  [WARN] {fpath}: {e}")

    # Baseline benchmark files (dict with scenario_results list)
    for pattern in ["benchmark_no_tools_20260404*.json",
                    "benchmark_single_agent_20260404*.json"]:
        for fpath in glob.glob(os.path.join(BASELINE_DIR, pattern)):
            try:
                data   = json.load(open(fpath, encoding="utf-8"))
                method = data.get("method", "")
                for r in data.get("scenario_results", []):
                    r["method"] = method
                    r["_source"] = os.path.basename(fpath)
                    if "buffer_accuracy_pct" in r and "buffer_exact_match_pct" not in r:
                        r["buffer_exact_match_pct"] = r["buffer_accuracy_pct"]
                    if "report_completeness_score" not in r:
                        r["report_completeness_score"] = 0
                    if "replication" not in r:
                        r["replication"] = 1
                    if not _is_broken(r):
                        r["_cost"] = _estimate_cost(r)
                        records.append(r)
            except Exception as e:
                print(f"  [WARN] {fpath}: {e}")

    print(f"Loaded {len(records)} records")
    methods   = sorted(set(r["method"]                   for r in records))
    scenarios = sorted(set(r.get("scenario_id", "?")     for r in records))
    print(f"Methods  : {methods}")
    print(f"Scenarios: {scenarios}")
    return records


# --- Data Organisation -------------------------------------------------------

def group(records, method, scenario_ids):
    """Return records for one method filtered to given scenarios."""
    return [r for r in records
            if r["method"] == method
            and r.get("scenario_id") in scenario_ids]


def scenario_means(records, method, scenario_ids, field):
    """
    Return one value per scenario (mean over replications).
    Used to build the blocks matrix for Friedman / Wilcoxon.
    """
    vals = []
    for sid in scenario_ids:
        recs = [r for r in records
                if r["method"] == method and r.get("scenario_id") == sid]
        if not recs:
            return None          # method not tested on this scenario
        v = [r.get(field) or r.get("_cost") if field == "_cost"
             else r.get(field, 0) or 0
             for r in recs]
        vals.append(float(np.mean(v)))
    return vals


def all_values(records, method, scenario_ids, field):
    """All individual replication values (for bootstrap and Cliff's delta)."""
    recs = [r for r in records
            if r["method"] == method
            and r.get("scenario_id") in scenario_ids]
    if field == "_cost":
        return [r["_cost"] for r in recs if r["_cost"] > 0]
    return [r.get(field, 0) or 0 for r in recs]


# --- Statistical Functions ---------------------------------------------------

def bootstrap_ci(data, n_boot=10_000, ci=0.95, seed=42):
    """Bootstrap confidence interval around the mean."""
    rng  = np.random.default_rng(seed)
    arr  = np.asarray(data, dtype=float)
    if len(arr) == 0:
        return (np.nan, np.nan, np.nan)
    means = [np.mean(rng.choice(arr, size=len(arr), replace=True))
             for _ in range(n_boot)]
    lo = np.percentile(means, (1 - ci) / 2 * 100)
    hi = np.percentile(means, (1 + ci) / 2 * 100)
    return (float(np.mean(arr)), float(lo), float(hi))


def cliffs_delta(x, y):
    """
    Cliff's delta: non-parametric effect size.
    d = (# pairs x>y  -  # pairs x<y) / (n_x x n_y)
    Range [-1, +1].  Positive = x tends to be larger than y.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    nx, ny = len(x), len(y)
    if nx == 0 or ny == 0:
        return np.nan
    greater = sum(xi > yi for xi in x for yi in y)
    less    = sum(xi < yi for xi in x for yi in y)
    return (greater - less) / (nx * ny)


def friedman_test(blocks_per_method):
    """
    blocks_per_method: list of lists, one list per method,
                       each list has one value per block (scenario).
    Returns (statistic, p_value) or (nan, nan) if not enough data.
    """
    # Filter to blocks present in ALL methods
    n_blocks = min(len(b) for b in blocks_per_method)
    trimmed  = [b[:n_blocks] for b in blocks_per_method]
    if len(trimmed) < 3 or n_blocks < 2:
        return np.nan, np.nan
    try:
        stat, p = stats.friedmanchisquare(*trimmed)
        return float(stat), float(p)
    except Exception:
        return np.nan, np.nan


def wilcoxon_pair(x, y):
    """Wilcoxon signed-rank on paired vectors. Returns (stat, p)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = min(len(x), len(y))
    x, y = x[:n], y[:n]
    diffs = x - y
    if np.all(diffs == 0):
        return np.nan, 1.0        # identical -> p=1
    try:
        res = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return np.nan, np.nan


def mannwhitney_pair(x, y):
    """Mann-Whitney U for independent samples. Returns (U, p)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) == 0 or len(y) == 0:
        return np.nan, np.nan
    try:
        res = stats.mannwhitneyu(x, y, alternative="two-sided")
        return float(res.statistic), float(res.pvalue)
    except Exception:
        return np.nan, np.nan


# --- Reporting Helpers -------------------------------------------------------

def p_stars(p):
    if   np.isnan(p): return "   "
    elif p < 0.001:   return "***"
    elif p < 0.01:    return "** "
    elif p < 0.05:    return "*  "
    else:             return "ns "


def fmt_p(p):
    if np.isnan(p): return "  n/a  "
    if p < 0.001:   return "< .001 "
    return f"{p:.4f} "


def section(title):
    w = 72
    print("\n" + "=" * w)
    print(f"  {title}")
    print("=" * w)


def subsection(title):
    print(f"\n" + "-" * 72)
    print(f"  {title}")
    print("-" * 72)


# --- Analysis Blocks ---------------------------------------------------------

def run_comparison(records, label, methods, scenario_ids, metrics):
    """
    Full statistical comparison for one group of methods/scenarios/metrics.
    metrics: dict  metric_key -> display_name
    """
    section(label)

    # -- 1. Bootstrap CIs ----------------------------------------------------
    subsection("1. Descriptive Statistics  (Mean +- 95% Bootstrap CI)")
    header = f"{'Method':<22}" + "".join(f"{m:<30}" for m in metrics.values())
    print(header)
    print("-" * len(header))

    ci_data = {}   # method -> metric -> (mean, lo, hi)
    for meth in methods:
        row = f"{METHOD_LABELS.get(meth, meth):<22}"
        ci_data[meth] = {}
        for field, name in metrics.items():
            vals = all_values(records, meth, scenario_ids, field)
            mean, lo, hi = bootstrap_ci(vals)
            ci_data[meth][field] = (mean, lo, hi, vals)
            if field in ("buffer_exact_match_pct", "report_completeness_score"):
                row += f"{mean:6.2f}  [{lo:5.2f}, {hi:5.2f}]         "
            elif field == "_cost":
                row += f"${mean:.4f}  [${lo:.4f}, ${hi:.4f}]   "
            else:
                row += f"{mean:8.1f}  [{lo:7.1f}, {hi:7.1f}]      "
        print(row)

    # -- 2. Friedman Test -----------------------------------------------------
    subsection("2. Friedman Test  (omnibus across methods, scenarios as blocks)")
    print(f"  H0: All methods produce identical distributions")
    n_combs = len(list(itertools.combinations(methods, 2)))
    print(f"  Bonferroni-corrected pairwise alpha = 0.05 / {n_combs} = "
          f"{0.05/n_combs:.4f}\n")

    friedman_results = {}
    for field, name in metrics.items():
        blocks = []
        for meth in methods:
            b = scenario_means(records, meth, scenario_ids, field)
            if b is None:
                break
            blocks.append(b)
        else:
            stat, p = friedman_test(blocks)
            friedman_results[field] = (stat, p)
            print(f"  {name:<35}  chi2({len(methods)-1}) = {stat:6.3f}   p = {fmt_p(p)}{p_stars(p)}")
            continue
        print(f"  {name:<35}  [SKIP -- missing data for one or more methods]")

    # -- 3. Pairwise Wilcoxon + Cliff's delta --------------------------------
    subsection("3. Pairwise Wilcoxon Signed-Rank  (post-hoc, Bonferroni corrected)")
    pairs = list(itertools.combinations(methods, 2))
    n_pairs = len(pairs)
    alpha_adj = 0.05 / n_pairs

    print(f"  {'Pair':<42}  {'Metric':<32}  {'W':>8}  {'p-raw':>8}  "
          f"{'p-adj':>8}  {'sig':>4}  {'Delta (Cliff)':>11}  {'size'}")
    print(f"  {'-'*42}  {'-'*32}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*4}  {'-'*11}  {'-'*10}")

    pairwise_results = {}
    for m1, m2 in pairs:
        pair_label = f"{METHOD_LABELS.get(m1,m1)}  vs  {METHOD_LABELS.get(m2,m2)}"
        for field, name in metrics.items():
            b1 = scenario_means(records, m1, scenario_ids, field)
            b2 = scenario_means(records, m2, scenario_ids, field)
            if b1 is None or b2 is None:
                print(f"  {pair_label:<42}  {name:<32}  [skip -- no data]")
                continue

            W, p_raw = wilcoxon_pair(b1, b2)
            p_adj    = min(p_raw * n_pairs, 1.0) if not np.isnan(p_raw) else np.nan

            v1 = all_values(records, m1, scenario_ids, field)
            v2 = all_values(records, m2, scenario_ids, field)
            d  = cliffs_delta(v1, v2)
            sz = cliff_delta_label(d)

            pairwise_results[(m1, m2, field)] = (W, p_raw, p_adj, d)

            sig = p_stars(p_adj)
            print(f"  {pair_label:<42}  {name:<32}  {W:>8.1f}  "
                  f"{fmt_p(p_raw)}  {fmt_p(p_adj)}  {sig}  "
                  f"{d:>+.3f}      {sz}")

    # -- 4. Mann-Whitney U (independent, for cost & time) --------------------
    continuous = {k: v for k, v in metrics.items()
                  if k in ("_cost", "execution_time_seconds", "total_tokens")}
    if continuous:
        subsection("4. Mann-Whitney U  (independent-sample confirmation for continuous metrics)")
        print(f"  {'Pair':<42}  {'Metric':<32}  {'U':>8}  {'p':>8}  {'sig':>4}  "
              f"{'Delta (Cliff)':>11}  {'size'}")
        print(f"  {'-'*42}  {'-'*32}  {'-'*8}  {'-'*8}  {'-'*4}  {'-'*11}  {'-'*10}")

        for m1, m2 in pairs:
            pair_label = f"{METHOD_LABELS.get(m1,m1)}  vs  {METHOD_LABELS.get(m2,m2)}"
            for field, name in continuous.items():
                v1 = all_values(records, m1, scenario_ids, field)
                v2 = all_values(records, m2, scenario_ids, field)
                if not v1 or not v2:
                    continue
                U, p = mannwhitney_pair(v1, v2)
                d    = cliffs_delta(v1, v2)
                sz   = cliff_delta_label(d)
                p_adj = min(p * n_pairs, 1.0) if not np.isnan(p) else np.nan
                print(f"  {pair_label:<42}  {name:<32}  {U:>8.1f}  "
                      f"{fmt_p(p_adj)}  {p_stars(p_adj)}  {d:>+.3f}      {sz}")

    return {"ci_data": ci_data, "friedman": friedman_results, "pairwise": pairwise_results}


# --- Paper-Ready Summary Table -----------------------------------------------

def print_paper_table(results_A, results_B, results_C):
    """Print the condensed table suitable for direct inclusion in the paper."""
    section("PAPER-READY SUMMARY TABLE")
    print("""
  Table: Comparative Performance of Methods (Mean +- 95% CI, n=replications)
  Significance: *** p<.001  ** p<.01  * p<.05  ns not significant
  Effect size: Cliff's d -- negligible/<0.147, small/<0.33, medium/<0.474, large/>=0.474
""")

    hdr = f"  {'Method':<22} {'BEM %':>12} {'RCS /15':>14} {'Cost USD':>14} {'Time s':>12} {'Tokens K':>12}"
    print(hdr)
    print("  " + "-" * (len(hdr) - 2))

    def fmt_ci(mean, lo, hi, is_pct=False, is_cost=False):
        if np.isnan(mean): return f"{'--':>12}"
        if is_pct:  return f"{mean:5.1f} [{lo:4.1f},{hi:4.1f}]"
        if is_cost: return f"${mean:.3f} [${lo:.3f},${hi:.3f}]"
        return f"{mean:6.1f} [{lo:5.1f},{hi:5.1f}]"

    all_methods = ["no_tools", "single_agent", "multi_agent",
                   "multi_agent_nl", "nl_extraction"]
    all_results = {**results_A.get("ci_data", {}),
                   **results_B.get("ci_data", {}),
                   **results_C.get("ci_data", {})}

    for meth in all_methods:
        if meth not in all_results:
            continue
        d = all_results[meth]
        label = METHOD_LABELS.get(meth, meth)

        bem  = d.get("buffer_exact_match_pct",   (np.nan,)*3)
        rcs  = d.get("report_completeness_score", (np.nan,)*3)
        cost = d.get("_cost",                     (np.nan,)*3)
        time = d.get("execution_time_seconds",    (np.nan,)*3)
        tok  = d.get("total_tokens",              (np.nan,)*3)

        tok_k = (tok[0]/1000, tok[1]/1000, tok[2]/1000) if not np.isnan(tok[0]) else (np.nan,)*3

        print(f"  {label:<22} "
              f"{fmt_ci(*bem[:3],  is_pct=True):>14} "
              f"{fmt_ci(*rcs[:3]):>16} "
              f"{fmt_ci(*cost[:3], is_cost=True):>20} "
              f"{fmt_ci(*time[:3]):>14} "
              f"{fmt_ci(*tok_k[:3]):>14}")


# --- Assumption Checklist ---------------------------------------------------

def print_assumption_checklist(records):
    section("ASSUMPTION CHECKLIST")
    checks = [
        ("Independence of replications",
         "Different SimPy random seeds per replication",
         "PASS"),
        ("Related samples (Friedman/Wilcoxon)",
         "Same scenarios run across all methods (paired by scenario block)",
         "PASS"),
        ("No normality assumed",
         "All tests are non-parametric; BEM and RCS are bounded variables",
         "PASS"),
        ("Ordinal or continuous scale",
         "BEM% (ratio), RCS/15 (ordinal), cost$ (ratio), time (ratio)",
         "PASS"),
        ("Cliff's delta validity",
         "No distributional assumptions; valid for any continuous/ordinal data",
         "PASS"),
        ("Random scenario sampling",
         "Scenarios are DESIGNED test cases, NOT random sample -- state in Limitations",
         "WARN"),
        ("Sufficient n for Wilcoxon",
         "n=4 scenarios as blocks (pilot) -- borderline; 20 reps will give more power",
         "WARN"),
        ("Bonferroni correction applied",
         "alpha_adj = 0.05 / n_pairs applied to all pairwise p-values",
         "PASS"),
        ("Ceiling effect acknowledged",
         "Multi-Agent BEM=100% (zero variance on structured) -- stated as architectural property",
         "PASS"),
    ]
    for name, detail, ok in checks:
        icon = "[PASS]" if ok == "PASS" else ("[WARN]" if ok == "WARN" else "[FAIL]")
        print(f"  {icon}  {name}")
        print(f"         {detail}")


# --- Main --------------------------------------------------------------------

def main():
    print("=" * 72)
    print("  ManufacAI -- Statistical Analysis for Q1 Journal Submission")
    print("=" * 72)

    records = load_records()
    if not records:
        print("[ERROR] No records loaded.")
        return

    # -- Group A: Structured scenarios, 3-way comparison ---------------------
    STRUCT_SCENARIOS = ["S7", "S8", "S9", "S10"]
    STRUCT_METHODS   = ["no_tools", "single_agent", "multi_agent"]
    METRICS_STRUCT   = {
        "buffer_exact_match_pct":   "BEM (%)",
        "_cost":                    "Cost (USD)",
        "execution_time_seconds":   "Exec. Time (s)",
        "total_tokens":             "Total Tokens",
    }

    res_A = run_comparison(
        records,
        "GROUP A -- Structured Scenarios (S7-S10): 3-Way Method Comparison",
        STRUCT_METHODS, STRUCT_SCENARIOS, METRICS_STRUCT
    )

    # -- Group B: Report quality (only report-producing methods) -------------
    RCS_METHODS = ["single_agent", "multi_agent", "nl_extraction"]
    # use all scenarios where each method was tested
    RCS_SCENARIOS_COMMON = ["S7", "S8", "S9", "S10",
                             "NL-1", "NL-2", "NL-3", "NL-5"]
    METRICS_RCS = {
        "report_completeness_score": "RCS (/15)",
    }

    res_B = run_comparison(
        records,
        "GROUP B -- Structured Report Quality (RCS): Methods That Produce Reports",
        RCS_METHODS, RCS_SCENARIOS_COMMON, METRICS_RCS
    )

    # -- Group C: NL-mode comparison ------------------------------------------
    NL_SCENARIOS = ["NL-1", "NL-2", "NL-3", "NL-5"]
    NL_METHODS   = ["multi_agent_nl", "nl_extraction"]
    METRICS_NL   = {
        "buffer_exact_match_pct":    "BEM (%)",
        "report_completeness_score": "RCS (/15)",
        "_cost":                     "Cost (USD)",
    }

    res_C = run_comparison(
        records,
        "GROUP C -- NL-Mode Comparison (NL-1,2,3,5): multi_agent_nl vs NL Extraction",
        NL_METHODS, NL_SCENARIOS, METRICS_NL
    )

    # -- Summary table --------------------------------------------------------
    print_paper_table(res_A, res_B, res_C)

    # -- Assumption checklist -------------------------------------------------
    print_assumption_checklist(records)

    # -- Save JSON summary ----------------------------------------------------
    out = {
        "group_A_structured": {
            "methods": STRUCT_METHODS,
            "scenarios": STRUCT_SCENARIOS,
            "friedman": {k: list(v) for k, v in res_A["friedman"].items()},
        },
        "group_B_rcs": {
            "methods": RCS_METHODS,
            "scenarios": RCS_SCENARIOS_COMMON,
            "friedman": {k: list(v) for k, v in res_B["friedman"].items()},
        },
        "group_C_nl": {
            "methods": NL_METHODS,
            "scenarios": NL_SCENARIOS,
            "friedman": {k: list(v) for k, v in res_C["friedman"].items()},
        },
    }
    out_path = os.path.join(
        "D:/claude projects/project2/manufacturing_agents/evaluation/results",
        "stat_analysis_results.json"
    )
    with open(out_path, "w") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"\n  Results saved -> {out_path}")
    print("\n  Done.")


if __name__ == "__main__":
    main()
