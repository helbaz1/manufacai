"""Headcount planning tools for manufacturing line staffing.

Includes takt time, operators needed, line balance efficiency,
OEE calculations, and cycle time analysis.
"""

import math


def calculate_takt_time(
    target_throughput: float, available_time_seconds: float
) -> dict:
    """Calculate takt time for the line.

    Takt time = available production time / customer demand.

    Args:
        target_throughput: Target output in parts per shift/period.
        available_time_seconds: Available production time in seconds per shift/period.

    Returns:
        dict with takt_time_seconds and description.
    """
    if target_throughput <= 0:
        return {"error": "Target throughput must be positive"}

    takt_time = available_time_seconds / target_throughput

    return {
        "takt_time_seconds": round(takt_time, 4),
        "takt_time_minutes": round(takt_time / 60, 4),
        "target_throughput": target_throughput,
        "available_time_seconds": available_time_seconds,
        "description": (
            f"Takt time: {takt_time:.2f}s ({takt_time/60:.2f} min). "
            f"One part must be produced every {takt_time:.2f}s to meet demand."
        ),
    }


def calculate_operators_needed(
    cycle_time: float, takt_time: float, target_efficiency: float = 0.85
) -> dict:
    """Calculate number of operators needed at a station.

    N = ceil(cycle_time / (takt_time * efficiency))

    Args:
        cycle_time: Station cycle time in seconds.
        takt_time: Line takt time in seconds.
        target_efficiency: Target line efficiency (default 0.85 = 85%).

    Returns:
        dict with operators_needed, utilization, description.
    """
    if takt_time <= 0:
        return {"error": "Takt time must be positive"}
    if target_efficiency <= 0 or target_efficiency > 1:
        return {"error": "Target efficiency must be between 0 and 1"}

    ideal_operators = cycle_time / (takt_time * target_efficiency)
    operators_needed = math.ceil(ideal_operators)
    utilization = cycle_time / (operators_needed * takt_time) if operators_needed > 0 else 0

    return {
        "operators_needed": operators_needed,
        "ideal_operators": round(ideal_operators, 4),
        "utilization_per_operator": round(utilization, 4),
        "cycle_time": cycle_time,
        "takt_time": takt_time,
        "description": (
            f"Need {operators_needed} operators (ideal: {ideal_operators:.2f}). "
            f"Utilization per operator: {utilization:.2%}"
        ),
    }


def calculate_line_balance_efficiency(
    station_cycle_times: list[float],
    num_workstations: int,
    bottleneck_time: float,
) -> dict:
    """Calculate line balance efficiency.

    Efficiency = sum(CT) / (N * max(CT)) * 100

    Args:
        station_cycle_times: List of cycle times for each station in seconds.
        num_workstations: Total number of workstations.
        bottleneck_time: Cycle time of the bottleneck station in seconds.

    Returns:
        dict with efficiency percentage, balance delay, description.
    """
    if num_workstations <= 0 or bottleneck_time <= 0:
        return {"error": "Number of workstations and bottleneck time must be positive"}

    total_ct = sum(station_cycle_times)
    efficiency = (total_ct / (num_workstations * bottleneck_time)) * 100
    balance_delay = 100 - efficiency
    smoothness_index = math.sqrt(
        sum((bottleneck_time - ct) ** 2 for ct in station_cycle_times)
    )

    return {
        "efficiency_pct": round(efficiency, 2),
        "balance_delay_pct": round(balance_delay, 2),
        "smoothness_index": round(smoothness_index, 4),
        "total_cycle_time": round(total_ct, 4),
        "bottleneck_time": bottleneck_time,
        "num_workstations": num_workstations,
        "description": (
            f"Line balance efficiency: {efficiency:.1f}%, "
            f"Balance delay: {balance_delay:.1f}%, "
            f"Smoothness index: {smoothness_index:.2f}"
        ),
    }


def calculate_target_cycle_time(takt_time: float, oee: float) -> dict:
    """Calculate target cycle time considering OEE.

    Target CT = Takt Time × OEE. The station must operate faster than
    takt time to compensate for downtime, speed losses, and quality losses.

    Args:
        takt_time: Takt time in seconds.
        oee: Overall Equipment Effectiveness (0-1).

    Returns:
        dict with target_cycle_time_seconds, description.
    """
    if oee <= 0 or oee > 1:
        return {"error": "OEE must be between 0 and 1"}

    target_ct = takt_time * oee

    return {
        "target_cycle_time_seconds": round(target_ct, 4),
        "takt_time_seconds": takt_time,
        "oee": oee,
        "description": (
            f"Target cycle time: {target_ct:.2f}s. "
            f"Station must process faster than {target_ct:.2f}s to meet "
            f"takt time of {takt_time:.2f}s given OEE of {oee:.2%}."
        ),
    }


def calculate_cycle_time_analysis(
    processing_times: dict[str, float],
    num_machines: dict[str, int],
    takt_time: float,
) -> dict:
    """Analyze effective cycle times per station.

    Effective CT = processing_time / num_machines.
    Flags stations where effective CT > takt time.

    Args:
        processing_times: dict of station_id -> mean processing time (seconds).
        num_machines: dict of station_id -> number of parallel machines.
        takt_time: Line takt time in seconds.

    Returns:
        dict with per-station analysis and bottleneck identification.
    """
    analysis = {}
    bottleneck_id = None
    max_effective_ct = 0

    for station_id, pt in processing_times.items():
        machines = num_machines.get(station_id, 1)
        effective_ct = pt / machines
        exceeds_takt = effective_ct > takt_time
        margin_pct = ((takt_time - effective_ct) / takt_time) * 100

        analysis[station_id] = {
            "processing_time": pt,
            "num_machines": machines,
            "effective_cycle_time": round(effective_ct, 4),
            "exceeds_takt": exceeds_takt,
            "margin_to_takt_pct": round(margin_pct, 2),
        }

        if effective_ct > max_effective_ct:
            max_effective_ct = effective_ct
            bottleneck_id = station_id

    return {
        "station_analysis": analysis,
        "bottleneck_station": bottleneck_id,
        "bottleneck_effective_ct": round(max_effective_ct, 4),
        "takt_time": takt_time,
        "stations_exceeding_takt": [
            sid for sid, a in analysis.items() if a["exceeds_takt"]
        ],
        "description": (
            f"Bottleneck: {bottleneck_id} (effective CT: {max_effective_ct:.2f}s). "
            f"Takt time: {takt_time:.2f}s. "
            f"Stations exceeding takt: {[sid for sid, a in analysis.items() if a['exceeds_takt']] or 'none'}"
        ),
    }


def calculate_oee(
    availability: float, performance: float, quality: float
) -> dict:
    """Calculate Overall Equipment Effectiveness.

    OEE = Availability × Performance × Quality

    Args:
        availability: A (0-1), ratio of actual run time to planned production time.
        performance: P (0-1), ratio of ideal cycle time to actual cycle time.
        quality: Q (0-1), first-pass yield rate.

    Returns:
        dict with oee value and sub-metrics.
    """
    for name, val in [("availability", availability), ("performance", performance), ("quality", quality)]:
        if val < 0 or val > 1:
            return {"error": f"{name} must be between 0 and 1, got {val}"}

    oee = availability * performance * quality

    # World-class benchmarks
    if oee >= 0.85:
        classification = "World-class"
    elif oee >= 0.65:
        classification = "Good"
    elif oee >= 0.40:
        classification = "Average"
    else:
        classification = "Below average"

    return {
        "oee": round(oee, 6),
        "oee_pct": round(oee * 100, 2),
        "availability": round(availability, 6),
        "performance": round(performance, 6),
        "quality": round(quality, 6),
        "classification": classification,
        "description": (
            f"OEE: {oee:.2%} ({classification}). "
            f"A={availability:.2%}, P={performance:.2%}, Q={quality:.2%}"
        ),
    }


def calculate_station_availability(mtbf: float, mttr: float) -> dict:
    """Calculate station availability from MTBF and MTTR.

    Availability = MTBF / (MTBF + MTTR)

    Args:
        mtbf: Mean Time Between Failures (hours).
        mttr: Mean Time To Repair (hours).

    Returns:
        dict with availability value.
    """
    if mtbf <= 0:
        return {"error": "MTBF must be positive"}
    if mttr < 0:
        return {"error": "MTTR cannot be negative"}

    availability = mtbf / (mtbf + mttr)

    return {
        "availability": round(availability, 6),
        "mtbf": mtbf,
        "mttr": mttr,
        "description": (
            f"Availability: {availability:.2%} (MTBF={mtbf}h, MTTR={mttr}h)"
        ),
    }


def calculate_performance_rate(
    ideal_cycle_time: float, actual_cycle_time: float
) -> dict:
    """Calculate performance rate.

    Performance = ideal_cycle_time / actual_cycle_time

    Args:
        ideal_cycle_time: Best achievable cycle time in seconds.
        actual_cycle_time: Actual average cycle time in seconds.

    Returns:
        dict with performance rate.
    """
    if actual_cycle_time <= 0:
        return {"error": "Actual cycle time must be positive"}
    if ideal_cycle_time <= 0:
        return {"error": "Ideal cycle time must be positive"}

    performance = min(ideal_cycle_time / actual_cycle_time, 1.0)

    return {
        "performance": round(performance, 6),
        "ideal_cycle_time": ideal_cycle_time,
        "actual_cycle_time": actual_cycle_time,
        "speed_loss_pct": round((1 - performance) * 100, 2),
        "description": (
            f"Performance: {performance:.2%} "
            f"(ideal={ideal_cycle_time:.2f}s, actual={actual_cycle_time:.2f}s, "
            f"speed loss: {(1-performance)*100:.1f}%)"
        ),
    }


# ─── Tool Definitions for Claude API ────────────────────────────────────────

HEADCOUNT_TOOL_DEFINITIONS = [
    {
        "name": "calculate_takt_time",
        "description": (
            "Calculate takt time: available production time divided by customer demand. "
            "Takt time sets the pace of production — one part must be completed every takt time interval."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "target_throughput": {
                    "type": "number",
                    "description": "Target output in parts per shift/period",
                },
                "available_time_seconds": {
                    "type": "number",
                    "description": "Available production time in seconds per shift/period",
                },
            },
            "required": ["target_throughput", "available_time_seconds"],
        },
    },
    {
        "name": "calculate_operators_needed",
        "description": (
            "Calculate how many operators a station needs. "
            "N = ceil(cycle_time / (takt_time × efficiency))."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "cycle_time": {"type": "number", "description": "Station cycle time in seconds"},
                "takt_time": {"type": "number", "description": "Line takt time in seconds"},
                "target_efficiency": {
                    "type": "number",
                    "description": "Target efficiency 0-1 (default 0.85)",
                },
            },
            "required": ["cycle_time", "takt_time"],
        },
    },
    {
        "name": "calculate_line_balance_efficiency",
        "description": (
            "Calculate line balance efficiency: sum(CT) / (N × max(CT)) × 100. "
            "Shows how well work is distributed across stations."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "station_cycle_times": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "Cycle times for each station in seconds",
                },
                "num_workstations": {"type": "integer", "description": "Total number of workstations"},
                "bottleneck_time": {
                    "type": "number",
                    "description": "Cycle time of the bottleneck station in seconds",
                },
            },
            "required": ["station_cycle_times", "num_workstations", "bottleneck_time"],
        },
    },
    {
        "name": "calculate_target_cycle_time",
        "description": (
            "Calculate target cycle time = takt_time × OEE. "
            "Stations must operate faster than this to meet demand given equipment losses."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "takt_time": {"type": "number", "description": "Takt time in seconds"},
                "oee": {"type": "number", "description": "OEE value (0-1)"},
            },
            "required": ["takt_time", "oee"],
        },
    },
    {
        "name": "calculate_cycle_time_analysis",
        "description": (
            "Analyze effective cycle times per station (processing_time / num_machines). "
            "Identifies which stations exceed takt time and the bottleneck."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "processing_times": {
                    "type": "object",
                    "description": "Dict of station_id -> mean processing time in seconds",
                    "additionalProperties": {"type": "number"},
                },
                "num_machines": {
                    "type": "object",
                    "description": "Dict of station_id -> number of parallel machines",
                    "additionalProperties": {"type": "integer"},
                },
                "takt_time": {"type": "number", "description": "Line takt time in seconds"},
            },
            "required": ["processing_times", "num_machines", "takt_time"],
        },
    },
    {
        "name": "calculate_oee",
        "description": (
            "Calculate Overall Equipment Effectiveness (OEE = A × P × Q). "
            "Classifies result as World-class (≥85%), Good (≥65%), Average (≥40%), or Below average."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "availability": {"type": "number", "description": "Availability rate (0-1)"},
                "performance": {"type": "number", "description": "Performance rate (0-1)"},
                "quality": {"type": "number", "description": "Quality/yield rate (0-1)"},
            },
            "required": ["availability", "performance", "quality"],
        },
    },
    {
        "name": "calculate_station_availability",
        "description": "Calculate availability = MTBF / (MTBF + MTTR) from failure and repair data.",
        "input_schema": {
            "type": "object",
            "properties": {
                "mtbf": {"type": "number", "description": "Mean Time Between Failures in hours"},
                "mttr": {"type": "number", "description": "Mean Time To Repair in hours"},
            },
            "required": ["mtbf", "mttr"],
        },
    },
    {
        "name": "calculate_performance_rate",
        "description": "Calculate performance rate = ideal_cycle_time / actual_cycle_time.",
        "input_schema": {
            "type": "object",
            "properties": {
                "ideal_cycle_time": {"type": "number", "description": "Best achievable cycle time in seconds"},
                "actual_cycle_time": {"type": "number", "description": "Actual average cycle time in seconds"},
            },
            "required": ["ideal_cycle_time", "actual_cycle_time"],
        },
    },
]

HEADCOUNT_TOOL_HANDLERS = {
    "calculate_takt_time": calculate_takt_time,
    "calculate_operators_needed": calculate_operators_needed,
    "calculate_line_balance_efficiency": calculate_line_balance_efficiency,
    "calculate_target_cycle_time": calculate_target_cycle_time,
    "calculate_cycle_time_analysis": calculate_cycle_time_analysis,
    "calculate_oee": calculate_oee,
    "calculate_station_availability": calculate_station_availability,
    "calculate_performance_rate": calculate_performance_rate,
}
