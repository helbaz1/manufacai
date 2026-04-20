"""Pydantic models for all inputs/outputs in the Manufacturing Agents system.

These schemas define the contracts between agents. Every agent receives and
returns structured data through these models.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ─── Input Models ────────────────────────────────────────────────────────────


class StationConfig(BaseModel):
    """Configuration for a single workstation in the manufacturing line."""
    station_id: str = Field(..., description="e.g., 'WS1'")
    name: str = Field(..., description="e.g., 'CNC Machining'")
    processing_time_mean: float = Field(..., description="Mean processing time in seconds")
    processing_time_std: float = Field(..., description="Std dev of processing time in seconds")
    num_machines: int = Field(1, description="Number of parallel machines at this station")
    mtbf: Optional[float] = Field(None, description="Mean time between failures in hours")
    mttr: Optional[float] = Field(None, description="Mean time to repair in hours")
    operators_per_machine: int = Field(1, description="Operators required per machine")
    quality_rate: float = Field(0.99, description="First-pass yield rate (0-1)")


class ManufacturingLineInput(BaseModel):
    """Complete input specification for a manufacturing line design problem."""
    line_name: str
    stations: list[StationConfig]
    arrival_rate: float = Field(..., description="Parts per hour arriving at the line")
    target_throughput: float = Field(..., description="Target parts per hour output")
    target_lead_time: float = Field(..., description="Target lead time in hours")
    max_wip: int = Field(..., description="Maximum work-in-process allowed")
    shift_hours: float = Field(8.0, description="Hours per shift")
    shifts_per_day: int = Field(2, description="Number of shifts per day")


# ─── Buffer Sizing Output ───────────────────────────────────────────────────


class BufferResult(BaseModel):
    """Buffer sizing result for a single inter-station buffer."""
    model_config = {"protected_namespaces": ()}
    buffer_id: str = Field(..., description="e.g., 'B_WS1_WS2'")
    upstream_station: str
    downstream_station: str
    recommended_size: int
    utilization_upstream: float
    utilization_downstream: float
    expected_queue_length: float
    blocking_probability: float
    model_used: str = Field(..., description="Queueing model used: 'M/M/1', 'M/M/c', 'M/M/1/K'")


class BottleneckAnalysis(BaseModel):
    """Result of bottleneck detection analysis."""
    bottleneck_station: str
    bottleneck_utilization: float
    station_rankings: dict[str, float] = Field(
        ..., description="Station ID -> utilization, sorted descending"
    )
    capacity_gap: float = Field(
        ..., description="Gap between current capacity and target throughput (parts/hr)"
    )


class BufferSizingOutput(BaseModel):
    """Complete output from the Buffer Sizing Agent."""
    buffers: list[BufferResult]
    total_buffer_capacity: int
    bottleneck: BottleneckAnalysis
    methodology_notes: str


# ─── Headcount Planning Output ──────────────────────────────────────────────


class StationOEE(BaseModel):
    """OEE breakdown for a single station."""
    station_id: str
    availability: float = Field(..., description="A = MTBF / (MTBF + MTTR), 0-1")
    performance: float = Field(..., description="P = ideal_ct / actual_ct, 0-1")
    quality: float = Field(..., description="Q = first-pass yield, 0-1")
    oee: float = Field(..., description="OEE = A * P * Q, 0-1")


class StationStaffing(BaseModel):
    """Staffing result for a single station."""
    station_id: str
    station_name: str
    operators_needed: int
    utilization_per_operator: float
    cycle_time_seconds: float
    takt_time_seconds: float
    target_cycle_time_seconds: float


class HeadcountOutput(BaseModel):
    """Complete output from the Headcount Planning Agent."""
    station_staffing: list[StationStaffing]
    station_oee: list[StationOEE]
    total_headcount: int
    line_takt_time: float = Field(..., description="Takt time in seconds")
    bottleneck_station: str
    line_balance_efficiency: float = Field(..., description="Percentage (0-100)")
    line_oee: float = Field(..., description="Overall line OEE (0-1)")


# ─── Simulation Output ──────────────────────────────────────────────────────


class SimulationKPIs(BaseModel):
    """KPIs collected from the discrete event simulation."""
    throughput: float = Field(..., description="Parts per hour")
    average_lead_time: float = Field(..., description="Hours")
    average_wip: float = Field(..., description="Average parts in system")
    station_utilizations: dict[str, float] = Field(
        ..., description="Station ID -> utilization (0-1)"
    )
    buffer_avg_levels: dict[str, float] = Field(
        ..., description="Buffer ID -> avg occupancy"
    )
    station_oee: dict[str, float] = Field(
        ..., description="Station ID -> simulated OEE (0-1)"
    )
    bottleneck_station: str
    simulation_duration_hours: float
    warmup_hours: float
    num_replications: int


class SimulationOutput(BaseModel):
    """Complete output from the Simulation Agent."""
    kpis: SimulationKPIs
    confidence_intervals: dict[str, tuple[float, float]] = Field(
        ..., description="KPI name -> (lower, upper) 95% CI"
    )


# ─── Validation Output ──────────────────────────────────────────────────────


class KPIComparison(BaseModel):
    """Comparison of a single KPI between analytical and simulation results."""
    kpi_name: str
    analytical_value: float
    simulation_value: float
    percentage_error: float
    within_tolerance: bool
    tolerance_pct: float = 5.0


class ValidationOutput(BaseModel):
    """Complete output from the Validation & Verification Agent."""
    sanity_checks_passed: bool
    sanity_check_details: list[str]
    comparisons: list[KPIComparison]
    littles_law_check: dict[str, float] = Field(
        ..., description="{'L': ..., 'lambda': ..., 'W': ..., 'L_calculated': ..., 'error_pct': ...}"
    )
    overall_pass: bool
    discrepancies: list[str]
    recommendations: list[str]


# ─── Final Report ────────────────────────────────────────────────────────────


class AgentMetrics(BaseModel):
    """Metrics for a single agent's execution."""
    agent_name: str
    api_calls: int
    input_tokens: int
    output_tokens: int
    tool_calls: int
    execution_time_seconds: float


class FinalReport(BaseModel):
    """Complete output from the Orchestrator, combining all agent results."""
    line_input: ManufacturingLineInput
    buffer_results: Optional[BufferSizingOutput] = None
    headcount_results: Optional[HeadcountOutput] = None
    simulation_results: Optional[SimulationOutput] = None
    validation_results: Optional[ValidationOutput] = None
    agents_used: list[str]
    summary: str = Field(..., description="LLM-generated executive summary")
    agent_metrics: list[AgentMetrics]
    total_api_calls: int
    total_tokens_used: int
    execution_time_seconds: float
    validation_iterations: int = 1
