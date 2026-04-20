"""Discrete event simulation tools using SimPy.

Builds and runs a serial manufacturing line simulation with:
- Poisson arrivals
- Normal processing times (clipped to positive)
- Finite buffers between stations (station-based pull model)
- Optional machine breakdowns (MTBF/MTTR)
- Multiple replications with confidence intervals
"""

import random
import statistics
from dataclasses import dataclass, field

import numpy as np
import simpy


@dataclass
class StationStats:
    """Statistics collector for a single station."""
    parts_processed: int = 0
    total_busy_time: float = 0.0
    total_blocked_time: float = 0.0
    total_downtime: float = 0.0


@dataclass
class SimulationResults:
    """Results from a single simulation replication."""
    throughput: float = 0.0
    average_lead_time: float = 0.0
    average_wip: float = 0.0
    station_utilizations: dict = field(default_factory=dict)
    buffer_avg_levels: dict = field(default_factory=dict)
    station_oee: dict = field(default_factory=dict)
    bottleneck_station: str = ""
    parts_completed: int = 0


def _run_single_replication(
    stations_config: list[dict],
    buffer_sizes: dict[str, int],
    sim_duration_hours: float,
    warmup_hours: float,
    arrival_rate: float,
    rng_seed: int,
) -> SimulationResults:
    """Run a single replication of the manufacturing line simulation.

    Uses a station-based architecture:
    - Source generates parts into the first buffer (Store)
    - Each station pulls from its input buffer, processes, pushes to output buffer
    - Sink collects completed parts from the last buffer

    Args:
        stations_config: List of station configs.
        buffer_sizes: Dict of buffer_id -> capacity.
        sim_duration_hours: Total simulation duration in hours.
        warmup_hours: Warmup period (statistics collected after this).
        arrival_rate: Parts per hour.
        rng_seed: Random seed.

    Returns:
        SimulationResults with all KPIs.
    """
    rng = random.Random(rng_seed)
    np_rng = np.random.RandomState(rng_seed)
    env = simpy.Environment()

    n_stations = len(stations_config)
    warmup_seconds = warmup_hours * 3600
    sim_seconds = sim_duration_hours * 3600

    # Create station resources (machines)
    station_resources = {}
    station_stats = {}
    for sc in stations_config:
        sid = sc["station_id"]
        station_resources[sid] = simpy.Resource(env, capacity=sc.get("num_machines", 1))
        station_stats[sid] = StationStats()

    # Create buffers (Stores) between stations + entry buffer + exit buffer
    # buffers[0] = entry buffer (source -> station 0)
    # buffers[i] for i in 1..n-1 = inter-station buffers
    # buffers[n] = exit buffer (station n-1 -> sink)
    stores = []
    buffer_ids = []

    # Entry buffer (unlimited capacity — arrival queue)
    stores.append(simpy.Store(env))
    buffer_ids.append("entry")

    # Inter-station buffers
    for i in range(n_stations - 1):
        up_id = stations_config[i]["station_id"]
        down_id = stations_config[i + 1]["station_id"]
        bid = f"B_{up_id}_{down_id}"
        cap = buffer_sizes.get(bid, 10)
        stores.append(simpy.Store(env, capacity=cap))
        buffer_ids.append(bid)

    # Exit buffer (unlimited)
    stores.append(simpy.Store(env))
    buffer_ids.append("exit")

    # Tracking
    buffer_levels_log = {bid: [] for bid in buffer_ids if bid not in ("entry", "exit")}
    parts_in_system = [0]
    wip_log = []
    lead_times = []
    parts_completed_after_warmup = [0]

    def source(env):
        """Generate parts with Poisson arrivals into the entry buffer."""
        part_id = 0
        while True:
            inter_arrival = rng.expovariate(arrival_rate / 3600)
            yield env.timeout(inter_arrival)
            part_id += 1
            parts_in_system[0] += 1
            yield stores[0].put((part_id, env.now))  # (part_id, arrival_time)

    def station_process(env, station_idx):
        """Station process: pull from input buffer, process, push to output buffer."""
        sc = stations_config[station_idx]
        sid = sc["station_id"]
        pt_mean = sc["processing_time_mean"]
        pt_std = sc["processing_time_std"]
        quality_rate = sc.get("quality_rate", 1.0)
        input_store = stores[station_idx]
        output_store = stores[station_idx + 1]

        while True:
            # Pull a part from input buffer (blocks if empty)
            part_id, arrival_time = yield input_store.get()

            # Request a machine
            with station_resources[sid].request() as req:
                yield req
                # Processing time (normal, clipped to positive)
                proc_time = max(1.0, np_rng.normal(pt_mean, pt_std))
                yield env.timeout(proc_time)

                if env.now > warmup_seconds:
                    station_stats[sid].parts_processed += 1
                    station_stats[sid].total_busy_time += proc_time

            # Quality check
            if rng.random() > quality_rate:
                parts_in_system[0] -= 1
                continue  # Part rejected, don't pass downstream

            # Push to output buffer (blocks if full — backpressure)
            blocked_start = env.now
            yield output_store.put((part_id, arrival_time))
            blocked_time = env.now - blocked_start
            if env.now > warmup_seconds and blocked_time > 0:
                station_stats[sid].total_blocked_time += blocked_time

    def sink(env):
        """Collect completed parts from the exit buffer."""
        exit_store = stores[-1]
        while True:
            part_id, arrival_time = yield exit_store.get()
            parts_in_system[0] -= 1
            if env.now > warmup_seconds:
                lead_time_hours = (env.now - arrival_time) / 3600
                lead_times.append(lead_time_hours)
                parts_completed_after_warmup[0] += 1

    def breakdown(env, station_id, resource, mtbf_hours, mttr_hours):
        """Simulate breakdowns by seizing a machine for repair duration."""
        while True:
            ttf = rng.expovariate(1.0 / (mtbf_hours * 3600))
            yield env.timeout(ttf)
            req = resource.request()
            yield req
            repair_time = rng.expovariate(1.0 / (mttr_hours * 3600))
            station_stats[station_id].total_downtime += repair_time
            yield env.timeout(repair_time)
            resource.release(req)

    def monitor(env):
        """Periodically record WIP and buffer levels."""
        while True:
            yield env.timeout(60)
            if env.now > warmup_seconds:
                wip_log.append(parts_in_system[0])
                for i, bid in enumerate(buffer_ids):
                    if bid in buffer_levels_log:
                        buffer_levels_log[bid].append(len(stores[i].items))

    # Start all processes
    env.process(source(env))
    env.process(sink(env))
    env.process(monitor(env))

    for idx in range(n_stations):
        env.process(station_process(env, idx))

    for sc in stations_config:
        if sc.get("mtbf") and sc.get("mttr"):
            env.process(
                breakdown(
                    env, sc["station_id"],
                    station_resources[sc["station_id"]],
                    sc["mtbf"], sc["mttr"],
                )
            )

    # Run
    env.run(until=sim_seconds)

    # Calculate results
    effective_duration = sim_seconds - warmup_seconds
    effective_hours = effective_duration / 3600

    throughput = parts_completed_after_warmup[0] / effective_hours if effective_hours > 0 else 0
    avg_lead_time = statistics.mean(lead_times) if lead_times else 0
    avg_wip = statistics.mean(wip_log) if wip_log else 0

    station_utils = {}
    station_oee_values = {}
    for sc in stations_config:
        sid = sc["station_id"]
        stats = station_stats[sid]
        n_machines = sc.get("num_machines", 1)
        utilization = stats.total_busy_time / (effective_duration * n_machines) if effective_duration > 0 else 0
        station_utils[sid] = round(min(utilization, 1.0), 6)

        # OEE from simulation
        availability = 1.0 - (stats.total_downtime / effective_duration) if effective_duration > 0 else 1.0
        availability = max(0, min(1, availability))
        performance = min(utilization / availability, 1.0) if availability > 0 else 0
        quality = sc.get("quality_rate", 1.0)
        station_oee_values[sid] = round(max(0, availability * performance * quality), 6)

    buffer_avgs = {}
    for bid, levels in buffer_levels_log.items():
        buffer_avgs[bid] = round(statistics.mean(levels), 4) if levels else 0.0

    bottleneck = max(station_utils, key=station_utils.get) if station_utils else ""

    return SimulationResults(
        throughput=round(throughput, 4),
        average_lead_time=round(avg_lead_time, 6),
        average_wip=round(avg_wip, 4),
        station_utilizations=station_utils,
        buffer_avg_levels=buffer_avgs,
        station_oee=station_oee_values,
        bottleneck_station=bottleneck,
        parts_completed=parts_completed_after_warmup[0],
    )


def run_serial_line_simulation(
    stations_config: list[dict],
    buffer_sizes: dict[str, int],
    arrival_rate: float,
    sim_duration_hours: float = 100,
    warmup_hours: float = 10,
    num_replications: int = 30,
    random_seed: int = 42,
) -> dict:
    """Run multiple replications of a serial manufacturing line simulation.

    Args:
        stations_config: List of station config dicts.
        buffer_sizes: Dict of buffer_id -> capacity.
        arrival_rate: Parts per hour.
        sim_duration_hours: Duration of each replication in hours.
        warmup_hours: Warmup period in hours.
        num_replications: Number of independent replications.
        random_seed: Base random seed.

    Returns:
        dict with averaged KPIs and confidence intervals.
    """
    all_results = []
    for rep in range(num_replications):
        seed = random_seed + rep * 1000
        result = _run_single_replication(
            stations_config, buffer_sizes,
            sim_duration_hours, warmup_hours,
            arrival_rate, seed,
        )
        all_results.append(result)

    # Aggregate results
    throughputs = [r.throughput for r in all_results]
    lead_times_list = [r.average_lead_time for r in all_results]
    wips = [r.average_wip for r in all_results]

    avg_throughput = statistics.mean(throughputs)
    avg_lead_time = statistics.mean(lead_times_list)
    avg_wip = statistics.mean(wips)

    # Average station utilizations
    station_ids = list(all_results[0].station_utilizations.keys())
    avg_utils = {}
    for sid in station_ids:
        vals = [r.station_utilizations.get(sid, 0) for r in all_results]
        avg_utils[sid] = round(statistics.mean(vals), 6)

    # Average buffer levels
    all_buffer_ids = list(all_results[0].buffer_avg_levels.keys())
    avg_buffers = {}
    for bid in all_buffer_ids:
        vals = [r.buffer_avg_levels.get(bid, 0) for r in all_results]
        avg_buffers[bid] = round(statistics.mean(vals), 4)

    # Average OEE
    avg_oee = {}
    for sid in station_ids:
        vals = [r.station_oee.get(sid, 0) for r in all_results]
        avg_oee[sid] = round(statistics.mean(vals), 6)

    # Confidence intervals (95%)
    def ci_95(values):
        if len(values) < 2:
            return (values[0], values[0])
        n = len(values)
        mean = statistics.mean(values)
        se = statistics.stdev(values) / (n ** 0.5)
        margin = 1.96 * se
        return (round(mean - margin, 6), round(mean + margin, 6))

    confidence_intervals = {
        "throughput": ci_95(throughputs),
        "average_lead_time": ci_95(lead_times_list),
        "average_wip": ci_95(wips),
    }

    bottleneck = max(avg_utils, key=avg_utils.get) if avg_utils else ""

    return {
        "throughput": round(avg_throughput, 4),
        "average_lead_time": round(avg_lead_time, 6),
        "average_wip": round(avg_wip, 4),
        "station_utilizations": avg_utils,
        "buffer_avg_levels": avg_buffers,
        "station_oee": avg_oee,
        "bottleneck_station": bottleneck,
        "confidence_intervals": confidence_intervals,
        "num_replications": num_replications,
        "sim_duration_hours": sim_duration_hours,
        "warmup_hours": warmup_hours,
        "description": (
            f"Simulation: {num_replications} replications, "
            f"{sim_duration_hours}h each ({warmup_hours}h warmup). "
            f"Throughput: {avg_throughput:.2f} parts/hr, "
            f"Lead time: {avg_lead_time:.4f}h, WIP: {avg_wip:.1f}, "
            f"Bottleneck: {bottleneck}"
        ),
    }


def get_confidence_intervals(
    values: list[float], confidence_level: float = 0.95
) -> dict:
    """Calculate confidence interval for a list of values.

    Args:
        values: List of observations (e.g., throughput from each replication).
        confidence_level: Confidence level (default 0.95 for 95% CI).

    Returns:
        dict with mean, std, ci_lower, ci_upper, margin.
    """
    from scipy import stats as scipy_stats

    n = len(values)
    if n < 2:
        return {"error": "Need at least 2 values for confidence interval"}

    mean = statistics.mean(values)
    std = statistics.stdev(values)
    se = std / (n ** 0.5)

    alpha = 1 - confidence_level
    t_critical = scipy_stats.t.ppf(1 - alpha / 2, df=n - 1)
    margin = t_critical * se

    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "standard_error": round(se, 6),
        "ci_lower": round(mean - margin, 6),
        "ci_upper": round(mean + margin, 6),
        "margin": round(margin, 6),
        "confidence_level": confidence_level,
        "n": n,
        "description": (
            f"{confidence_level:.0%} CI: [{mean - margin:.4f}, {mean + margin:.4f}] "
            f"(mean={mean:.4f}, n={n})"
        ),
    }


# ─── Tool Definitions for Claude API ────────────────────────────────────────

SIMULATION_TOOL_DEFINITIONS = [
    {
        "name": "run_serial_line_simulation",
        "description": (
            "Run a discrete event simulation of a serial manufacturing line using SimPy. "
            "Models Poisson arrivals, normal processing times, finite buffers, and optional "
            "machine breakdowns. Runs multiple replications and returns averaged KPIs with "
            "95% confidence intervals. Returns throughput, lead time, WIP, station utilizations, "
            "buffer levels, OEE, and bottleneck identification."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "stations_config": {
                    "type": "array",
                    "description": "List of station configs",
                    "items": {
                        "type": "object",
                        "properties": {
                            "station_id": {"type": "string"},
                            "processing_time_mean": {"type": "number", "description": "Mean processing time in seconds"},
                            "processing_time_std": {"type": "number", "description": "Std dev in seconds"},
                            "num_machines": {"type": "integer", "description": "Parallel machines (default 1)"},
                            "mtbf": {"type": "number", "description": "Mean time between failures in hours (optional)"},
                            "mttr": {"type": "number", "description": "Mean time to repair in hours (optional)"},
                            "quality_rate": {"type": "number", "description": "First-pass yield 0-1 (default 1.0)"},
                        },
                        "required": ["station_id", "processing_time_mean", "processing_time_std"],
                    },
                },
                "buffer_sizes": {
                    "type": "object",
                    "description": "Buffer capacities: {'B_WS1_WS2': 5, 'B_WS2_WS3': 3, ...}",
                    "additionalProperties": {"type": "integer"},
                },
                "arrival_rate": {"type": "number", "description": "Parts per hour"},
                "sim_duration_hours": {"type": "number", "description": "Simulation duration in hours (default 100)"},
                "warmup_hours": {"type": "number", "description": "Warmup period in hours (default 10)"},
                "num_replications": {"type": "integer", "description": "Number of replications (default 30)"},
                "random_seed": {"type": "integer", "description": "Base random seed (default 42)"},
            },
            "required": ["stations_config", "buffer_sizes", "arrival_rate"],
        },
    },
    {
        "name": "get_confidence_intervals",
        "description": (
            "Calculate confidence interval for a list of values using t-distribution. "
            "Use for post-hoc analysis of simulation replications."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "values": {
                    "type": "array",
                    "items": {"type": "number"},
                    "description": "List of observations",
                },
                "confidence_level": {
                    "type": "number",
                    "description": "Confidence level (default 0.95)",
                },
            },
            "required": ["values"],
        },
    },
]

SIMULATION_TOOL_HANDLERS = {
    "run_serial_line_simulation": run_serial_line_simulation,
    "get_confidence_intervals": get_confidence_intervals,
}
