"""Configuration for the ManufacAI multi-agent system.

This module is **model-agnostic**. Any tool-capable chat LLM can be used for
each agent role by setting the corresponding model identifier below to a
value accepted by your chosen provider's client library.

The five agent roles are grouped into two tiers:

    ORCHESTRATOR_MODEL / SIMULATION_MODEL  -> higher-capability tier
    BUFFER_MODEL / HEADCOUNT_MODEL / VALIDATION_MODEL  -> lighter tier

Replace the placeholder strings below with the model identifiers exposed by
your LLM provider.
"""

import os


# ---------------------------------------------------------------------------
# API credentials (loaded from environment — never commit secrets)
# ---------------------------------------------------------------------------
LLM_API_KEY = os.environ.get("LLM_API_KEY", "")
LLM_BASE_URL = os.environ.get("LLM_BASE_URL", "")


# ---------------------------------------------------------------------------
# Model assignments — replace with any tool-capable chat LLM of your choice.
# ---------------------------------------------------------------------------
# Higher-capability tier (orchestration + simulation interpretation)
ORCHESTRATOR_MODEL = "<higher-capability-model-id>"
SIMULATION_MODEL = "<higher-capability-model-id>"

# Lighter tier (closed-form analytical sub-agents)
BUFFER_MODEL = "<lighter-model-id>"
HEADCOUNT_MODEL = "<lighter-model-id>"
VALIDATION_MODEL = "<lighter-model-id>"


# ---------------------------------------------------------------------------
# Agent runtime configuration
# ---------------------------------------------------------------------------
MAX_TOKENS = 4096
MAX_VALIDATION_RETRIES = 2
VALIDATION_TOLERANCE_PCT = 5.0


# ---------------------------------------------------------------------------
# Simulation defaults (SimPy discrete-event simulation)
# ---------------------------------------------------------------------------
DEFAULT_SIM_DURATION_HOURS = 100
DEFAULT_WARMUP_HOURS = 10
DEFAULT_NUM_REPLICATIONS = 30
DEFAULT_RANDOM_SEED = 42
