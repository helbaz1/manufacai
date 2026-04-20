"""Metrics collection for paper evaluation.

Tracks API calls, tokens, timing, and tool usage across all agents.
"""

import json
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path


@dataclass
class RunMetrics:
    """Metrics for a complete orchestrator run."""
    run_id: str = ""
    timestamp: str = ""
    user_request: str = ""
    agents_used: list[str] = field(default_factory=list)
    agent_metrics: list[dict] = field(default_factory=list)
    total_api_calls: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_tool_calls: int = 0
    execution_time_seconds: float = 0.0
    validation_iterations: int = 1
    validation_passed: bool = False

    def add_agent_metrics(self, metrics: dict):
        self.agent_metrics.append(metrics)
        self.agents_used.append(metrics["agent_name"])
        self.total_api_calls += metrics["api_calls"]
        self.total_input_tokens += metrics["input_tokens"]
        self.total_output_tokens += metrics["output_tokens"]
        self.total_tool_calls += metrics["tool_calls"]

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def to_dict(self) -> dict:
        d = asdict(self)
        d["total_tokens"] = self.total_tokens
        return d

    def save(self, output_dir: str):
        """Save metrics to a JSON file."""
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        filepath = path / f"metrics_{self.run_id}.json"
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    def summary(self) -> str:
        """Return a human-readable summary of the run metrics."""
        lines = [
            f"Run: {self.run_id}",
            f"Agents used: {', '.join(self.agents_used)}",
            f"Total API calls: {self.total_api_calls}",
            f"Total tokens: {self.total_tokens:,} (input: {self.total_input_tokens:,}, output: {self.total_output_tokens:,})",
            f"Total tool calls: {self.total_tool_calls}",
            f"Execution time: {self.execution_time_seconds:.1f}s",
            f"Validation iterations: {self.validation_iterations}",
            f"Validation passed: {self.validation_passed}",
            "",
            "Per-agent breakdown:",
        ]
        for m in self.agent_metrics:
            lines.append(
                f"  {m['agent_name']}: {m['api_calls']} API calls, "
                f"{m['input_tokens'] + m['output_tokens']:,} tokens, "
                f"{m['tool_calls']} tool calls, "
                f"{m['execution_time_seconds']:.1f}s"
            )
        return "\n".join(lines)
