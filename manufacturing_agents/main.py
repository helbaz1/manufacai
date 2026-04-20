"""Main entry point for the Manufacturing Agents system.

Usage:
    python -m manufacturing_agents.main --example four_station
    python -m manufacturing_agents.main --input path/to/config.json
    python -m manufacturing_agents.main --example four_station --verbose
"""

import argparse
import json
import logging
import os
import sys
import time
from datetime import datetime

from manufacturing_agents.agents.orchestrator import OrchestratorAgent
from manufacturing_agents.evaluation.metrics import RunMetrics


EXAMPLES_DIR = os.path.join(os.path.dirname(__file__), "examples")

DEFAULT_REQUEST = (
    "I need to design a 4-station serial manufacturing line. "
    "Station 1 is CNC machining with 2 machines, average 120s per part. "
    "Station 2 is assembly, single station, 90s average. "
    "Station 3 is quality inspection at 60s, and station 4 is packaging at 45s. "
    "We need 24 parts per hour throughput with lead time under 30 minutes. "
    "What buffer sizes do I need, how many operators, and will this design meet our targets?"
)


def load_example(name: str) -> dict:
    """Load an example scenario by name."""
    filepath = os.path.join(EXAMPLES_DIR, f"{name}.json")
    if not os.path.exists(filepath):
        available = [f.replace(".json", "") for f in os.listdir(EXAMPLES_DIR) if f.endswith(".json")]
        print(f"Example '{name}' not found. Available: {available}")
        sys.exit(1)
    with open(filepath, "r") as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="Manufacturing Line Design Multi-Agent System"
    )
    parser.add_argument(
        "--example",
        type=str,
        help="Name of example scenario (e.g., 'four_station_line')",
    )
    parser.add_argument(
        "--input",
        type=str,
        help="Path to custom input JSON file",
    )
    parser.add_argument(
        "--request",
        type=str,
        default=DEFAULT_REQUEST,
        help="Natural language request (default: full design request)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose logging",
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="evaluation/results",
        help="Directory to save run metrics",
    )

    args = parser.parse_args()

    # Setup logging
    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Load line configuration
    if args.example:
        line_config = load_example(args.example)
    elif args.input:
        with open(args.input, "r") as f:
            line_config = json.load(f)
    else:
        print("Please specify --example or --input")
        parser.print_help()
        sys.exit(1)

    # Check API key
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY environment variable not set.")
        print("Set it with: export ANTHROPIC_API_KEY='your-key-here'")
        sys.exit(1)

    # Initialize metrics
    run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    metrics = RunMetrics(
        run_id=run_id,
        timestamp=datetime.now().isoformat(),
        user_request=args.request,
    )

    print("=" * 70)
    print("Manufacturing Line Design - Multi-Agent System")
    print("=" * 70)
    print(f"\nLine: {line_config.get('line_name', 'Unknown')}")
    print(f"Stations: {len(line_config.get('stations', []))}")
    print(f"Request: {args.request[:100]}...")
    print("=" * 70)

    # Run orchestrator
    start_time = time.time()
    orchestrator = OrchestratorAgent()

    print("\nStarting orchestration...\n")
    result = orchestrator.orchestrate(args.request, line_config)

    elapsed = time.time() - start_time
    metrics.execution_time_seconds = elapsed

    # Collect orchestrator metrics
    metrics.add_agent_metrics(orchestrator.get_metrics())

    # Print results
    print("\n" + "=" * 70)
    print("FINAL REPORT")
    print("=" * 70)
    print(result)

    # Print metrics
    print("\n" + "=" * 70)
    print("RUN METRICS")
    print("=" * 70)
    print(metrics.summary())

    # Save metrics
    log_dir = os.path.join(os.path.dirname(__file__), args.log_dir)
    metrics.save(log_dir)
    print(f"\nMetrics saved to: {log_dir}/metrics_{run_id}.json")


if __name__ == "__main__":
    main()
