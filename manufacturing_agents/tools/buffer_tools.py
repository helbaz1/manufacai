"""Buffer sizing tools using queueing theory.

Implements M/M/1, M/M/c, and M/M/1/K queueing models for calculating
optimal inter-station buffer sizes in manufacturing lines.
"""

import math

import numpy as np
from scipy.special import factorial
from scipy.optimize import minimize_scalar


def calculate_mm1_metrics(arrival_rate: float, service_rate: float) -> dict:
    """Calculate M/M/1 queueing metrics.

    Single-server queue with Poisson arrivals and exponential service times.

    Args:
        arrival_rate: λ (arrivals per time unit)
        service_rate: μ (services per time unit)

    Returns:
        dict with rho, Lq, Wq, L, W
    """
    if service_rate <= 0:
        return {"error": "Service rate must be positive"}
    rho = arrival_rate / service_rate
    if rho >= 1:
        return {
            "error": f"System unstable: utilization rho={rho:.4f} >= 1. "
            "Arrival rate must be less than service rate.",
            "rho": rho,
        }

    Lq = (rho ** 2) / (1 - rho)  # Expected queue length
    Wq = Lq / arrival_rate        # Expected wait time in queue
    L = rho / (1 - rho)           # Expected number in system
    W = L / arrival_rate           # Expected time in system

    return {
        "rho": round(rho, 6),
        "Lq": round(Lq, 6),
        "Wq": round(Wq, 6),
        "L": round(L, 6),
        "W": round(W, 6),
        "description": (
            f"Utilization: {rho:.2%}, Avg queue length: {Lq:.2f}, "
            f"Avg wait in queue: {Wq:.4f}, Avg in system: {L:.2f}, "
            f"Avg time in system: {W:.4f}"
        ),
    }


def calculate_mmc_metrics(
    arrival_rate: float, service_rate: float, num_servers: int
) -> dict:
    """Calculate M/M/c queueing metrics using Erlang-C formula.

    Multi-server queue with Poisson arrivals and exponential service times.

    Args:
        arrival_rate: λ (arrivals per time unit)
        service_rate: μ per server (services per time unit per server)
        num_servers: c (number of parallel servers)

    Returns:
        dict with rho, P0, C_erlang, Lq, Wq, L, W
    """
    c = num_servers
    if c <= 0:
        return {"error": "Number of servers must be positive"}
    if service_rate <= 0:
        return {"error": "Service rate must be positive"}

    rho = arrival_rate / (c * service_rate)
    if rho >= 1:
        return {
            "error": f"System unstable: utilization rho={rho:.4f} >= 1",
            "rho": rho,
        }

    a = arrival_rate / service_rate  # offered load

    # Calculate P0 (probability of empty system)
    sum_terms = sum((a ** n) / math.factorial(n) for n in range(c))
    last_term = (a ** c) / (math.factorial(c) * (1 - rho))
    P0 = 1.0 / (sum_terms + last_term)

    # Erlang-C probability (probability of queueing)
    C_erlang = ((a ** c) / math.factorial(c)) * (1 / (1 - rho)) * P0

    Lq = C_erlang * rho / (1 - rho)
    Wq = Lq / arrival_rate
    W = Wq + 1 / service_rate
    L = arrival_rate * W

    return {
        "rho": round(rho, 6),
        "P0": round(P0, 6),
        "C_erlang": round(C_erlang, 6),
        "Lq": round(Lq, 6),
        "Wq": round(Wq, 6),
        "L": round(L, 6),
        "W": round(W, 6),
        "num_servers": c,
        "description": (
            f"Utilization per server: {rho:.2%}, "
            f"Prob of queueing (Erlang-C): {C_erlang:.4f}, "
            f"Avg queue length: {Lq:.2f}, Avg in system: {L:.2f}"
        ),
    }


def calculate_mm1k_metrics(
    arrival_rate: float, service_rate: float, capacity_k: int
) -> dict:
    """Calculate M/M/1/K queueing metrics (finite buffer).

    Single-server queue with finite capacity K (including the one in service).

    Args:
        arrival_rate: λ (arrivals per time unit)
        service_rate: μ (services per time unit)
        capacity_k: K (max number of entities in system, including in service)

    Returns:
        dict with rho, P_blocking, effective_throughput, L, W, Lq, Wq
    """
    if service_rate <= 0:
        return {"error": "Service rate must be positive"}
    if capacity_k <= 0:
        return {"error": "Capacity K must be positive"}

    rho = arrival_rate / service_rate
    K = capacity_k

    if abs(rho - 1.0) < 1e-10:
        # Special case: rho = 1
        P0 = 1.0 / (K + 1)
        Pn = [P0] * (K + 1)
    else:
        P0 = (1 - rho) / (1 - rho ** (K + 1))
        Pn = [P0 * (rho ** n) for n in range(K + 1)]

    P_blocking = Pn[K]  # Probability system is full
    effective_lambda = arrival_rate * (1 - P_blocking)

    # Expected number in system
    if abs(rho - 1.0) < 1e-10:
        L = K / 2.0
    else:
        L = (rho / (1 - rho)) - ((K + 1) * rho ** (K + 1)) / (1 - rho ** (K + 1))

    W = L / effective_lambda if effective_lambda > 0 else float("inf")
    Lq = L - (1 - Pn[0])  # Queue length = in system - in service
    Wq = Lq / effective_lambda if effective_lambda > 0 else float("inf")

    return {
        "rho": round(rho, 6),
        "capacity_K": K,
        "P_blocking": round(P_blocking, 6),
        "effective_throughput": round(effective_lambda, 6),
        "L": round(L, 6),
        "W": round(W, 6),
        "Lq": round(max(0, Lq), 6),
        "Wq": round(max(0, Wq), 6),
        "description": (
            f"Buffer capacity: {K}, Blocking probability: {P_blocking:.4%}, "
            f"Effective throughput: {effective_lambda:.2f}, "
            f"Avg queue length: {max(0, Lq):.2f}"
        ),
    }


def optimize_buffer_size(
    arrival_rate: float,
    service_rate: float,
    target_blocking_prob: float,
    max_buffer: int = 50,
) -> dict:
    """Find minimum buffer size to achieve target blocking probability.

    Uses M/M/1/K model to find the smallest K where P(blocking) <= target.

    Args:
        arrival_rate: λ (arrivals per time unit)
        service_rate: μ (services per time unit)
        target_blocking_prob: Maximum acceptable blocking probability (e.g., 0.01)
        max_buffer: Maximum buffer size to search (default 50)

    Returns:
        dict with optimal_buffer_size, actual_blocking_prob, details
    """
    rho = arrival_rate / service_rate

    for K in range(1, max_buffer + 1):
        result = calculate_mm1k_metrics(arrival_rate, service_rate, K)
        if "error" in result:
            continue
        if result["P_blocking"] <= target_blocking_prob:
            return {
                "optimal_buffer_size": K,
                "actual_blocking_prob": result["P_blocking"],
                "target_blocking_prob": target_blocking_prob,
                "effective_throughput": result["effective_throughput"],
                "rho": rho,
                "description": (
                    f"Minimum buffer size K={K} achieves blocking prob "
                    f"{result['P_blocking']:.4%} <= target {target_blocking_prob:.4%}"
                ),
            }

    return {
        "optimal_buffer_size": max_buffer,
        "actual_blocking_prob": (
            calculate_mm1k_metrics(arrival_rate, service_rate, max_buffer)
            .get("P_blocking", 1.0)
        ),
        "target_blocking_prob": target_blocking_prob,
        "warning": f"Could not achieve target within max_buffer={max_buffer}",
    }


def detect_bottleneck(stations_utilizations: dict[str, float]) -> dict:
    """Identify the bottleneck station based on utilization.

    Args:
        stations_utilizations: dict of station_id -> utilization (0-1)

    Returns:
        dict with bottleneck station, rankings, and capacity analysis
    """
    if not stations_utilizations:
        return {"error": "No station utilizations provided"}

    sorted_stations = sorted(
        stations_utilizations.items(), key=lambda x: x[1], reverse=True
    )
    bottleneck_id, bottleneck_util = sorted_stations[0]

    near_bottleneck_threshold = 0.9 * bottleneck_util
    near_bottlenecks = [
        sid for sid, util in sorted_stations[1:]
        if util >= near_bottleneck_threshold
    ]

    return {
        "bottleneck_station": bottleneck_id,
        "bottleneck_utilization": round(bottleneck_util, 6),
        "station_rankings": {sid: round(u, 6) for sid, u in sorted_stations},
        "near_bottleneck_stations": near_bottlenecks,
        "is_balanced": (sorted_stations[-1][1] / bottleneck_util) > 0.85 if bottleneck_util > 0 else True,
        "description": (
            f"Bottleneck: {bottleneck_id} at {bottleneck_util:.2%} utilization. "
            f"Near-bottlenecks: {near_bottlenecks or 'none'}"
        ),
    }


# ─── Tool Definitions for Claude API ────────────────────────────────────────

BUFFER_TOOL_DEFINITIONS = [
    {
        "name": "calculate_mm1_metrics",
        "description": (
            "Calculate M/M/1 queueing model metrics for a single-server station. "
            "Returns utilization (rho), expected queue length (Lq), expected wait "
            "time (Wq), expected number in system (L), and expected time in system (W)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arrival_rate": {
                    "type": "number",
                    "description": "Arrival rate λ in parts per hour",
                },
                "service_rate": {
                    "type": "number",
                    "description": "Service rate μ in parts per hour",
                },
            },
            "required": ["arrival_rate", "service_rate"],
        },
    },
    {
        "name": "calculate_mmc_metrics",
        "description": (
            "Calculate M/M/c queueing model metrics for a multi-server station "
            "using the Erlang-C formula. Use this when a station has multiple "
            "parallel machines."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arrival_rate": {
                    "type": "number",
                    "description": "Arrival rate λ in parts per hour",
                },
                "service_rate": {
                    "type": "number",
                    "description": "Service rate μ per server in parts per hour",
                },
                "num_servers": {
                    "type": "integer",
                    "description": "Number of parallel servers (machines) c",
                },
            },
            "required": ["arrival_rate", "service_rate", "num_servers"],
        },
    },
    {
        "name": "calculate_mm1k_metrics",
        "description": (
            "Calculate M/M/1/K queueing model metrics for a finite-buffer system. "
            "Returns blocking probability, effective throughput, and queue metrics. "
            "K is the total system capacity including the entity being served."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arrival_rate": {
                    "type": "number",
                    "description": "Arrival rate λ in parts per hour",
                },
                "service_rate": {
                    "type": "number",
                    "description": "Service rate μ in parts per hour",
                },
                "capacity_k": {
                    "type": "integer",
                    "description": "System capacity K (buffer size + 1 for server)",
                },
            },
            "required": ["arrival_rate", "service_rate", "capacity_k"],
        },
    },
    {
        "name": "optimize_buffer_size",
        "description": (
            "Find the minimum buffer size that achieves a target blocking probability. "
            "Searches K values from 1 to max_buffer using the M/M/1/K model."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "arrival_rate": {
                    "type": "number",
                    "description": "Arrival rate λ in parts per hour",
                },
                "service_rate": {
                    "type": "number",
                    "description": "Service rate μ in parts per hour",
                },
                "target_blocking_prob": {
                    "type": "number",
                    "description": "Maximum acceptable blocking probability (e.g., 0.01 for 1%)",
                },
                "max_buffer": {
                    "type": "integer",
                    "description": "Maximum buffer size to search (default 50)",
                },
            },
            "required": ["arrival_rate", "service_rate", "target_blocking_prob"],
        },
    },
    {
        "name": "detect_bottleneck",
        "description": (
            "Identify the bottleneck station by ranking stations by utilization. "
            "Also identifies near-bottleneck stations and whether the line is balanced."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "stations_utilizations": {
                    "type": "object",
                    "description": "Dict of station_id -> utilization (0-1). Example: {'WS1': 0.75, 'WS2': 0.92}",
                    "additionalProperties": {"type": "number"},
                },
            },
            "required": ["stations_utilizations"],
        },
    },
]

BUFFER_TOOL_HANDLERS = {
    "calculate_mm1_metrics": calculate_mm1_metrics,
    "calculate_mmc_metrics": calculate_mmc_metrics,
    "calculate_mm1k_metrics": calculate_mm1k_metrics,
    "optimize_buffer_size": optimize_buffer_size,
    "detect_bottleneck": detect_bottleneck,
}
