# Wi-Fi / LTE-U (CSAT) / LAA (LBT) Coexistence Simulator + RL Control (Q-Learning)

A lightweight, **pure-Python**, **slot-based** coexistence simulator for unlicensed spectrum sharing between **multiple Wi-Fi nodes** and an **LTE node** operating in either:

- **LTE-U (CSAT)**: duty-cycle based channel access  
- **LAA (LBT)**: listen-before-talk based channel access

On top of the simulator, this project includes a **tabular Q-Learning controller** that learns an online policy (e.g., **channel selection** and, for CSAT, **duty selection**) to improve coexistence.

---

## Why this project (for reviewers)

This repo is meant to be easy to evaluate quickly:

- Clear separation of **Scenario → World/Topology → Simulator → Metrics → RL → Visualization/Reporting**
- Outputs are reproducible: **plots + per-step RL logs (CSV) + case summary tables**
- RL control is explainable (tabular Q-table + discretized state bins)

---

## Key Features

### Simulation
- Slot-based time evolution (configurable slot time / control interval)
- Multiple Wi-Fi nodes + optional LTE node
- Multi-channel abstraction (`num_channels`)
- Track per-node offered load and throughput
- Collect channel busy / occupancy metrics and queue/delay proxies

### LTE modes
- **CSAT**: duty cycle (on/off) behavior (duty is controllable by RL)
- **LBT**: listen before talk behavior (channel selection is controllable by RL)

### RL control (tabular Q-learning)
- Discretized state (e.g., busy ratio bins / Wi-Fi quality bins / stability bins)
- Action space:
  - Channel selection (for both modes)
  - Duty selection (for CSAT)
- Step-level logging for every `(state, action, reward, metrics...)`

### Visualization & reporting
- Live dashboard plot (throughput / offered load / quality metrics / actions / stability)
- Batch case runner to generate `report_cases_summary*.csv`
- RL per-step trace export: `rl_trace_*.csv`

---

## Repository Structure

> Main entry points (typical usage):
- `main_single.py` — run a single scenario (baseline / non-RL)
- `main_rl.py` — run a single scenario with RL control + dashboard + logs
- `report_suite.py` — run a suite of cases and export summary tables

> Core simulator:
- `sim.py` — main simulation loop (slot stepping, calling nodes, collecting stats)
- `world.py` — world container: nodes, channels, aggregated stats, snapshot APIs
- `channel.py` — channel model / busy ratio / occupancy
- `nodes.py` — Wi-Fi node and LTE nodes (CSAT / LBT behavior)
- `topology.py` — topology + distance/SNR mapping helpers
- `scenarios.py` — scenario builder (`build_world(...)`) that assembles a world

> RL components:
- `rl_env.py` — environment wrapper for RL (state, step, reward integration)
- `rl_agent.py` — Q-learning agent (epsilon-greedy, Q table update)
- `rl_metrics.py` — reward + metric computations (fairness, retry/fail, occupancy, stability)
- `rl_step_logger.py` — per-step logger exporting CSV/text traces

> Plotting:
- `plot_topology.py` — node placement / SNR rings visualization
- `plot_dynamic.py` — live dashboard (throughput/metrics/actions)

---

## Quick Start

### 1) Environment
Recommended: Python 3.9+ (3.10/3.11 tested commonly).

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
# source .venv/bin/activate

pip install -U pip
pip install numpy pandas matplotlib
