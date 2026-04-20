"""Validation and verification tools.

Compares analytical results (queueing theory) against simulation results,
performs sanity checks on all agent outputs, and verifies Little's Law.
"""


def compare_kpis(
    analytical_kpis: dict[str, float],
    simulation_kpis: dict[str, float],
    tolerances: dict[str, float] | None = None,
) -> dict:
    """Compare analytical vs simulation KPIs.

    Args:
        analytical_kpis: Dict of KPI name -> analytical value.
        simulation_kpis: Dict of KPI name -> simulation value.
        tolerances: Dict of KPI name -> tolerance percentage (default 5% for all).

    Returns:
        dict with per-KPI comparisons and overall pass/fail.
    """
    default_tolerance = 5.0
    comparisons = []
    all_pass = True

    common_kpis = set(analytical_kpis.keys()) & set(simulation_kpis.keys())

    for kpi_name in sorted(common_kpis):
        a_val = analytical_kpis[kpi_name]
        s_val = simulation_kpis[kpi_name]
        tol = (tolerances or {}).get(kpi_name, default_tolerance)

        if a_val == 0:
            pct_error = 0.0 if s_val == 0 else 100.0
        else:
            pct_error = abs(a_val - s_val) / abs(a_val) * 100

        within = pct_error <= tol

        if not within:
            all_pass = False

        comparisons.append({
            "kpi_name": kpi_name,
            "analytical_value": round(a_val, 6),
            "simulation_value": round(s_val, 6),
            "percentage_error": round(pct_error, 2),
            "within_tolerance": within,
            "tolerance_pct": tol,
        })

    num_failed = sum(1 for c in comparisons if not c["within_tolerance"])
    status = "ALL PASS" if all_pass else f"{num_failed} FAILED"
    details = "; ".join(
        "{}: {:.1f}% error ({})".format(
            c["kpi_name"], c["percentage_error"], "PASS" if c["within_tolerance"] else "FAIL"
        )
        for c in comparisons
    )

    return {
        "comparisons": comparisons,
        "overall_pass": all_pass,
        "num_kpis_compared": len(comparisons),
        "num_failed": num_failed,
        "description": f"Compared {len(comparisons)} KPIs. {status}. {details}",
    }


def check_littles_law(
    throughput: float, wip: float, lead_time: float
) -> dict:
    """Verify Little's Law: L = lambda * W.

    Args:
        throughput: lambda (parts per hour).
        wip: L (average number of parts in system).
        lead_time: W (average time in system in hours).

    Returns:
        dict with verification result and error percentage.
    """
    if throughput <= 0:
        return {"error": "Throughput must be positive"}

    L_calculated = throughput * lead_time
    error_pct = abs(wip - L_calculated) / wip * 100 if wip > 0 else 0

    return {
        "L_observed": round(wip, 4),
        "lambda": round(throughput, 4),
        "W": round(lead_time, 6),
        "L_calculated": round(L_calculated, 4),
        "error_pct": round(error_pct, 2),
        "holds": error_pct < 10,  # Allow some tolerance due to transient effects
        "description": (
            f"Little's Law: L = lambda*W -> {L_calculated:.2f} = {throughput:.2f} * {lead_time:.4f}. "
            f"Observed L = {wip:.2f}. Error: {error_pct:.1f}%. "
            f"{'HOLDS' if error_pct < 10 else 'VIOLATED'}"
        ),
    }


def statistical_comparison(
    analytical_value: float,
    simulation_values: list[float],
    confidence_level: float = 0.95,
) -> dict:
    """Test whether analytical value falls within the simulation confidence interval.

    Args:
        analytical_value: The theoretical/analytical value.
        simulation_values: List of simulation replication values.
        confidence_level: Confidence level (default 0.95).

    Returns:
        dict with CI, whether analytical value is within CI, and interpretation.
    """
    import statistics as stats_module
    from scipy import stats as scipy_stats

    n = len(simulation_values)
    if n < 2:
        return {"error": "Need at least 2 simulation values"}

    mean = stats_module.mean(simulation_values)
    std = stats_module.stdev(simulation_values)
    se = std / (n ** 0.5)

    alpha = 1 - confidence_level
    t_critical = scipy_stats.t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_critical * se
    ci_lower = mean - margin
    ci_upper = mean + margin

    within_ci = ci_lower <= analytical_value <= ci_upper

    return {
        "analytical_value": round(analytical_value, 6),
        "simulation_mean": round(mean, 6),
        "simulation_std": round(std, 6),
        "ci_lower": round(ci_lower, 6),
        "ci_upper": round(ci_upper, 6),
        "within_ci": within_ci,
        "confidence_level": confidence_level,
        "n_replications": n,
        "description": (
            f"Analytical: {analytical_value:.4f}, Sim mean: {mean:.4f}. "
            f"{confidence_level:.0%} CI: [{ci_lower:.4f}, {ci_upper:.4f}]. "
            f"Analytical {'IS' if within_ci else 'IS NOT'} within CI."
        ),
    }


def check_feasibility(
    stations: list[dict],
    arrival_rate: float,
    warn_threshold: float = 0.85,
    error_threshold: float = 1.0,
) -> dict:
    """Check manufacturing line feasibility based on utilization thresholds.

    Computes rho = arrival_rate * service_time_mean / (60 * num_machines) for
    each station and flags warnings (rho > warn_threshold) and errors (rho >= error_threshold).

    Args:
        stations: List of station dicts with station_id, num_machines, service_time_mean (minutes).
        arrival_rate: Jobs per hour.
        warn_threshold: Utilization level triggering a WARNING (default 0.85).
        error_threshold: Utilization level triggering an ERROR / infeasible (default 1.0).

    Returns:
        dict with per-station feasibility, warnings, errors, and overall status.
    """
    station_results = []
    warnings = []
    errors = []

    for s in stations:
        sid = s.get("station_id", "?")
        n = max(s.get("num_machines", 1), 1)
        mu_per_machine = 60.0 / max(s.get("service_time_mean", 1.0), 0.001)
        rho = arrival_rate / (n * mu_per_machine)

        if rho >= error_threshold:
            status = "INFEASIBLE"
            errors.append(
                f"{sid}: rho={rho:.3f} >= {error_threshold} — station is over capacity, "
                f"queue will grow unboundedly"
            )
        elif rho > warn_threshold:
            status = "WARNING"
            warnings.append(
                f"{sid}: rho={rho:.3f} > {warn_threshold} — high utilization, "
                f"large buffers required, delays likely"
            )
        else:
            status = "OK"

        station_results.append({
            "station_id": sid,
            "utilization_rho": round(rho, 4),
            "num_machines": n,
            "status": status,
        })

    overall = "INFEASIBLE" if errors else ("WARNING" if warnings else "FEASIBLE")
    bottleneck = max(station_results, key=lambda x: x["utilization_rho"])["station_id"]

    return {
        "overall_status": overall,
        "feasible": overall != "INFEASIBLE",
        "bottleneck_station": bottleneck,
        "station_results": station_results,
        "warnings": warnings,
        "errors": errors,
        "num_warnings": len(warnings),
        "num_errors": len(errors),
        "description": (
            f"Feasibility check: {overall}. "
            + (f"ERRORS: {'; '.join(errors)}. " if errors else "")
            + (f"WARNINGS: {'; '.join(warnings)}. " if warnings else "")
            + f"Bottleneck: {bottleneck}."
        ),
    }


def verify_agent_output(agent_name: str, output_data: dict) -> dict:
    """Perform sanity checks on an agent's output.

    Checks:
    - Values are positive where expected
    - Utilizations are between 0 and 1
    - Buffer sizes are reasonable (1-100)
    - OEE is between 0 and 1
    - Headcount is positive integer

    Args:
        agent_name: Name of the agent whose output is being verified.
        output_data: The agent's output as a dict.

    Returns:
        dict with passed/failed checks and details.
    """
    checks = []
    all_pass = True

    def add_check(name, passed, detail=""):
        nonlocal all_pass
        if not passed:
            all_pass = False
        checks.append({"check": name, "passed": passed, "detail": detail})

    if agent_name == "buffer_sizing":
        buffers = output_data.get("buffers", [])
        for b in buffers:
            size = b.get("recommended_size", 0)
            add_check(
                f"Buffer {b.get('buffer_id', '?')} size positive",
                size > 0,
                f"Size: {size}",
            )
            add_check(
                f"Buffer {b.get('buffer_id', '?')} size reasonable",
                1 <= size <= 100,
                f"Size: {size}",
            )
            for key in ["utilization_upstream", "utilization_downstream"]:
                val = b.get(key, -1)
                add_check(
                    f"Buffer {b.get('buffer_id', '?')} {key} in [0,1]",
                    0 <= val <= 1,
                    f"Value: {val}",
                )

    elif agent_name == "headcount":
        total = output_data.get("total_headcount", 0)
        add_check("Total headcount positive", total > 0, f"Total: {total}")

        for s in output_data.get("station_staffing", []):
            ops = s.get("operators_needed", 0)
            add_check(
                f"Station {s.get('station_id', '?')} operators positive",
                ops > 0,
                f"Operators: {ops}",
            )

        line_oee = output_data.get("line_oee", -1)
        add_check("Line OEE in [0,1]", 0 <= line_oee <= 1, f"OEE: {line_oee}")

        for oee_data in output_data.get("station_oee", []):
            val = oee_data.get("oee", -1)
            add_check(
                f"Station {oee_data.get('station_id', '?')} OEE in [0,1]",
                0 <= val <= 1,
                f"OEE: {val}",
            )

        efficiency = output_data.get("line_balance_efficiency", -1)
        add_check(
            "Line balance efficiency in [0,100]",
            0 <= efficiency <= 100,
            f"Efficiency: {efficiency}%",
        )

    elif agent_name == "simulation":
        kpis = output_data.get("kpis", output_data)
        throughput = kpis.get("throughput", -1)
        add_check("Throughput positive", throughput > 0, f"Throughput: {throughput}")

        lead_time = kpis.get("average_lead_time", -1)
        add_check("Lead time positive", lead_time > 0, f"Lead time: {lead_time}h")

        wip = kpis.get("average_wip", -1)
        add_check("WIP non-negative", wip >= 0, f"WIP: {wip}")

        for sid, util in kpis.get("station_utilizations", {}).items():
            add_check(
                f"Station {sid} utilization in [0,1]",
                0 <= util <= 1,
                f"Utilization: {util}",
            )

        for sid, oee_val in kpis.get("station_oee", {}).items():
            add_check(
                f"Station {sid} simulated OEE in [0,1]",
                0 <= oee_val <= 1,
                f"OEE: {oee_val}",
            )

    num_failed = sum(1 for c in checks if not c["passed"])
    status = "ALL PASS" if all_pass else "{} FAILED".format(num_failed)

    return {
        "agent_name": agent_name,
        "all_passed": all_pass,
        "num_checks": len(checks),
        "num_failed": num_failed,
        "checks": checks,
        "description": "Verified {}: {} checks, {}".format(agent_name, len(checks), status),
    }


# ─── Tool Definitions for Claude API ────────────────────────────────────────

VALIDATION_TOOL_DEFINITIONS = [
    {
        "name": "check_feasibility",
        "description": (
            "Check manufacturing line feasibility by computing utilization (rho) for each station. "
            "Flags WARNING when rho > 0.85 (high utilization, large buffers needed) and "
            "ERROR when rho >= 1.0 (infeasible — queue grows unboundedly). "
            "Always call this FIRST before recommending buffer sizes."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "stations": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "station_id": {"type": "string"},
                            "num_machines": {"type": "integer"},
                            "service_time_mean": {"type": "number"},
                        },
                        "required": ["station_id", "num_machines", "service_time_mean"],
                    },
                    "description": "List of stations with service times in minutes",
                },
                "arrival_rate": {
                    "type": "number",
                    "description": "Jobs per hour",
                },
                "warn_threshold": {
                    "type": "number",
                    "description": "Utilization threshold for WARNING (default 0.85)",
                },
                "error_threshold": {
                    "type": "number",
                    "description": "Utilization threshold for ERROR/infeasible (default 1.0)",
                },
            },
            "required": ["stations", "arrival_rate"],
        },
    },
    {
        "name": "compare_kpis",
        "description": (
            "Compare analytical KPIs (from queueing theory) against simulation KPIs. "
            "Calculates percentage error for each KPI and checks against tolerance (default 5%)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "analytical_kpis": {
                    "type": "object",
                    "description": "Dict of KPI name -> analytical value",
                    "additionalProperties": {"type": "number"},
                },
                "simulation_kpis": {
                    "type": "object",
                    "description": "Dict of KPI name -> simulation value",
                    "additionalProperties": {"type": "number"},
                },
                "tolerances": {
                    "type": "object",
                    "description": "Dict of KPI name -> tolerance % (default 5 for all)",
                    "additionalProperties": {"type": "number"},
                },
            },
            "required": ["analytical_kpis", "simulation_kpis"],
        },
    },
    {
        "name": "check_littles_law",
        "description": (
            "Verify Little's Law: L = lambda * W. Checks if observed WIP matches "
            "throughput * lead time within 10% tolerance."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "throughput": {"type": "number", "description": "lambda in parts per hour"},
                "wip": {"type": "number", "description": "L, average parts in system"},
                "lead_time": {"type": "number", "description": "W, average time in system in hours"},
            },
            "required": ["throughput", "wip", "lead_time"],
        },
    },
    {
        "name": "statistical_comparison",
        "description": (
            "Test whether an analytical value falls within the simulation confidence interval. "
            "Uses t-distribution for small-sample CI."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "analytical_value": {"type": "number", "description": "The theoretical value"},
                "simulation_values": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Values from each simulation replication",
                },
                "confidence_level": {
                    "type": "number",
                    "description": "Confidence level (default 0.95)",
                },
            },
            "required": ["analytical_value", "simulation_values"],
        },
    },
    {
        "name": "verify_agent_output",
        "description": (
            "Sanity-check an agent's output. Verifies values are positive, "
            "utilizations in [0,1], buffer sizes reasonable, OEE in [0,1], etc."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "agent_name": {
                    "type": "string",
                    "description": "Agent name: 'buffer_sizing', 'headcount', or 'simulation'",
                    "enum": ["buffer_sizing", "headcount", "simulation"],
                },
                "output_data": {
                    "type": "object",
                    "description": "The agent's output as a JSON object",
                },
            },
            "required": ["agent_name", "output_data"],
        },
    },
]

VALIDATION_TOOL_HANDLERS = {
    "check_feasibility": check_feasibility,
    "compare_kpis": compare_kpis,
    "check_littles_law": check_littles_law,
    "statistical_comparison": statistical_comparison,
    "verify_agent_output": verify_agent_output,
}
