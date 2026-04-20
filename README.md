# ManufacAI

**A Multi-Agent LLM Framework with Closed-Form Analytical Engineering Tools for Automated Manufacturing Line Analysis**

This repository contains the reference implementation, agent prompts, analytical tools, and benchmark scenarios accompanying the paper *ManufacAI: A Multi-Agent LLM Framework with Closed-Form Analytical Engineering Tools for Automated Manufacturing Line Analysis* (submitted to *Computers & Industrial Engineering*).

---

## Overview

ManufacAI orchestrates a team of specialist LLM agents that collaborate with closed-form analytical tools (queueing theory, OEE, line balance) and discrete-event simulation (SimPy) to produce feasibility-checked buffer, headcount, and throughput recommendations for multi-station manufacturing lines.

The framework is **model-agnostic**: any tool-capable chat LLM may be plugged into the orchestrator and sub-agents through the configuration module. The reported experiments use a two-tier configuration (a higher-capability model for orchestration and simulation; a lighter model for the analytical sub-agents).

> **Note on the reference implementation.** The code in this repository uses one concrete LLM provider SDK so that the benchmark results reported in the paper are exactly reproducible. The architecture itself — orchestrator, specialist sub-agents, closed-form analytical tools, validation loop — is independent of the provider and can be adapted to any tool-calling chat LLM by substituting the client in `manufacturing_agents/agents/base_agent.py` and updating `config.py`.

---

## Repository Structure

```
manufacturing_agents/
├── agents/            # Orchestrator + 4 specialist agents
│   ├── base_agent.py
│   ├── orchestrator.py
│   ├── buffer_sizing.py
│   ├── headcount_planning.py
│   ├── simulation.py
│   └── validation.py
├── tools/             # Closed-form analytical + simulation tools
│   ├── buffer_tools.py         # M/M/1, M/M/c, M/M/1/K
│   ├── headcount_tools.py      # Takt, OEE, line balance
│   ├── simulation_tools.py     # SimPy DES engine
│   └── validation_tools.py     # Feasibility rules
├── prompts/           # Agent system prompts (.txt)
├── models/
│   └── schemas.py     # Pydantic data models
├── evaluation/
│   ├── benchmark.py           # Core benchmarking framework
│   ├── stat_analysis.py       # Friedman, Wilcoxon, Cliff's delta, bootstrap
│   ├── generate_figures_caie.py
│   └── scenarios/             # Benchmark scenario JSONs (S7–S12, NL-1..NL-5)
├── api.py             # Public API: run_analysis()
├── config.py          # Model & runtime configuration (edit to plug in any LLM)
└── requirements.txt
```

---

## Installation

```bash
git clone https://github.com/<user>/manufacai.git
cd manufacai
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r manufacturing_agents/requirements.txt
```

---

## Configuration

1. Copy the example environment file and add your LLM provider credentials:

   ```bash
   cp .env.example .env
   ```

2. Edit `manufacturing_agents/config.py` to specify the models used for each agent role. Any tool-using chat LLM is supported; defaults can be replaced with the model of your choice.

---

## Reproducing the Paper Results

Benchmark scenarios S7–S12 and NL-1..NL-5 are included under `manufacturing_agents/evaluation/scenarios/`.

```bash
# Run all paper scenarios (multi-agent configuration)
python -m manufacturing_agents.evaluation.benchmark --method multi_agent --scenarios S7-S12

# Run statistical analysis on the produced results
python -m manufacturing_agents.evaluation.stat_analysis

# Regenerate all paper figures
python -m manufacturing_agents.evaluation.generate_figures_caie
```

Expected per-scenario runtime with the default configuration: ~60–90 seconds. Total cost for the full 20-replication evaluation is approximately USD 80 at the LLM provider rates reported in the paper.

---

## Citation

If you use this code, please cite:

```bibtex
@article{manufacai2026,
  title   = {ManufacAI: A Multi-Agent LLM Framework with Closed-Form Analytical
             Engineering Tools for Automated Manufacturing Line Analysis},
  author  = {<authors>},
  journal = {Computers \& Industrial Engineering},
  year    = {2026}
}
```

---

## License

Released under the MIT License. See [`LICENSE`](LICENSE).
