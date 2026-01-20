# report_suite.py (v4_3-compatible)
# Batch runner to generate baseline / fixed / heuristic coexistence results for the Wi-Fi/LTE simulator.

from __future__ import annotations

import os
import csv
from datetime import datetime
from typing import Any, Dict

from scenarios import build_world
from sim import run_sim
from config import CCA_SLOT_US
from nodes import LteCsatNode, LteLbtNode
from rl_metrics import jain_fairness


def _slots_from_seconds(dt_s: float) -> int:
    return max(1, int(dt_s / (CCA_SLOT_US * 1e-6)))


def apply_action_to_lte(world, action: Dict[str, Any]) -> None:
    """Apply channel/duty action to LTE nodes (CSAT/LBT)."""
    ch = action.get("channel", None)
    duty = action.get("duty", None)

    if ch is not None:
        for n in world.nodes:
            if isinstance(n, (LteCsatNode, LteLbtNode)):
                n.set_rl(channel=int(ch))

    if duty is not None:
        for n in world.nodes:
            if isinstance(n, LteCsatNode):
                n.set_rl(duty=float(duty))


def window_observation(world, snap0: dict, snap1: dict, window_s: float) -> dict:
    """Compute v4_3 window metrics + derived fields (fairness, avg busy, etc.)."""
    m = world.window_stats(snap0, snap1, window_s=window_s)

    # Derived metrics (align with main_rl.py / rl_env.py)
    wifi_tputs = list(m.get("wifi_thr_per_node", {}).values())
    m["wifi_jain_fairness"] = jain_fairness(wifi_tputs)

    busy = m.get("busy_ratio_per_channel", {})
    m["busy_ratio_avg"] = (sum(busy.values()) / len(busy)) if busy else 0.0

    occ = m.get("lte_occupancy_per_channel", {})
    m["lte_occupancy_avg"] = (sum(occ.values()) / len(occ)) if occ else 0.0

    # CSAT local sensing (energy detect) busy ratio (optional)
    csat_nodes = [n for n in world.nodes if isinstance(n, LteCsatNode)]
    if csat_nodes:
        vals = [float(getattr(n, "last_sense_busy_ratio", 0.0)) for n in csat_nodes]
        m["csat_sensed_busy_ratio_avg"] = sum(vals) / len(vals)
    else:
        m["csat_sensed_busy_ratio_avg"] = 0.0

    return m


def _fmt_action(action: dict) -> str:
    if not action:
        return ""
    if "duty" in action:
        return f"ch={action.get('channel')} duty={action.get('duty')}"
    if "channel" in action:
        return f"ch={action.get('channel')}"
    return str(action)


def run_fixed(world, sim_time_s: float, fixed_action: dict) -> dict:
    """Apply one fixed action for whole run, then compute run-level metrics."""
    world.reset_rl_counters()
    apply_action_to_lte(world, fixed_action)

    snap0 = world.snapshot()
    run_sim(world, _slots_from_seconds(sim_time_s), progress_callback=None)
    snap1 = world.snapshot()

    obs = window_observation(world, snap0, snap1, window_s=sim_time_s)
    obs["policy"] = "fixed"
    obs["action"] = fixed_action
    return obs


def run_plain(world, sim_time_s: float) -> dict:
    """No control (baseline) run-level metrics."""
    world.reset_rl_counters()
    snap0 = world.snapshot()
    run_sim(world, _slots_from_seconds(sim_time_s), progress_callback=None)
    snap1 = world.snapshot()

    obs = window_observation(world, snap0, snap1, window_s=sim_time_s)
    obs["policy"] = "plain"
    obs["action"] = {}
    return obs


def choose_heuristic_action(prev_obs: dict | None, num_channels: int, lte_mode: str) -> dict:
    """Heuristic:
    - pick channel with minimum previous busy ratio
    - if CSAT: set duty inversely to chosen channel busy ratio (clamped)
    """
    if prev_obs is None:
        best_ch = 0
        best_busy = 0.0
    else:
        busy = prev_obs.get("busy_ratio_per_channel", {}) or {}
        best_ch = 0
        best_busy = 1e9
        for ch in range(num_channels):
            b = float(busy.get(ch, 0.0))
            if b < best_busy:
                best_busy = b
                best_ch = ch

    if lte_mode.upper() == "CSAT":
        duty = 1.0 - 0.5 * float(best_busy)
        duty = max(0.1, min(0.9, duty))
        return {"channel": int(best_ch), "duty": float(round(duty, 2))}
    return {"channel": int(best_ch)}


def run_heuristic(world, sim_time_s: float, lte_mode: str, control_interval_s: float = 0.2) -> dict:
    """Step control every control_interval_s and apply heuristic action."""
    world.reset_rl_counters()
    steps = max(1, int(sim_time_s / control_interval_s))
    step_s = sim_time_s / steps

    prev_obs = None
    snap_run0 = world.snapshot()

    for _ in range(steps):
        action = choose_heuristic_action(prev_obs, num_channels=len(world.channels), lte_mode=lte_mode)
        apply_action_to_lte(world, action)

        snap0 = world.snapshot()
        run_sim(world, _slots_from_seconds(step_s), progress_callback=None)
        snap1 = world.snapshot()
        prev_obs = window_observation(world, snap0, snap1, window_s=step_s)

    snap_run1 = world.snapshot()
    obs = window_observation(world, snap_run0, snap_run1, window_s=sim_time_s)
    obs["policy"] = "heuristic"
    obs["action"] = {"note": "min-busy-channel (+inverse duty for CSAT)"}
    return obs


def flatten_obs_for_csv(case: dict, obs: dict) -> dict:
    """Flatten nested dict fields into strings for CSV."""
    out = {
        "name": case["name"],
        "topo_type": case["topo_type"],
        "lte_mode": case["lte_mode"],
        "num_wifi": case["num_wifi"],
        "num_lte": case["num_lte"],
        "num_channels": case["num_channels"],
        "wifi_channel_policy": case["wifi_channel_policy"],
        "sim_time_s": case["sim_time_s"],
        "policy": obs.get("policy", ""),
        "action": _fmt_action(obs.get("action", {})),

        "wifi_avg_Mbps": float(obs.get("avg_wifi_thr_Mbps", 0.0)),
        "lte_csat_avg_Mbps": float(obs.get("avg_lte_csat_thr_Mbps", 0.0)),
        "lte_lbt_avg_Mbps": float(obs.get("avg_lte_lbt_thr_Mbps", 0.0)),
        "wifi_jain": float(obs.get("wifi_jain_fairness", 1.0)),
        "wifi_fail_rate": float(obs.get("wifi_fail_rate", 0.0)),
        "wifi_retry_rate": float(obs.get("wifi_retry_rate", 0.0)),
        "wifi_drops": int(obs.get("wifi_drops", 0)),
        "busy_ratio_avg": float(obs.get("busy_ratio_avg", 0.0)),
        "lte_occ_avg": float(obs.get("lte_occupancy_avg", 0.0)),
        "queue_backlog_Mbits_avg": float(obs.get("queue_backlog_bits_avg", 0.0)) / 1e6,
        "hol_delay_ms_avg": float(obs.get("hol_delay_s_avg", 0.0)) * 1e3,

        "wifi_thr_per_node": str(obs.get("wifi_thr_per_node", {})),
        "lte_csat_thr_per_node": str(obs.get("lte_csat_thr_per_node", {})),
        "lte_lbt_thr_per_node": str(obs.get("lte_lbt_thr_per_node", {})),
        "busy_ratio_per_channel": str(obs.get("busy_ratio_per_channel", {})),
        "lte_occupancy_per_channel": str(obs.get("lte_occupancy_per_channel", {})),
    }
    return out


def run_case(case: dict) -> dict:
    world = build_world(
        num_wifi=case["num_wifi"],
        num_lte=case["num_lte"],
        topo_type=case["topo_type"],
        lte_mode=case["lte_mode"],
        num_channels=case["num_channels"],
        channel_policy=case["wifi_channel_policy"],
    )

    if case["policy"] == "plain":
        obs = run_plain(world, sim_time_s=case["sim_time_s"])
    elif case["policy"] == "fixed":
        obs = run_fixed(world, sim_time_s=case["sim_time_s"], fixed_action=case["fixed_action"])
    elif case["policy"] == "heuristic":
        obs = run_heuristic(
            world,
            sim_time_s=case["sim_time_s"],
            lte_mode=case["lte_mode"],
            control_interval_s=case.get("control_interval_s", 0.2),
        )
    else:
        raise ValueError(f"Unknown policy: {case['policy']}")

    return flatten_obs_for_csv(case, obs)


def main():
    OUT_DIR = "results"
    os.makedirs(OUT_DIR, exist_ok=True)

    # Edit here to match your report plan.
    cases = [
        # Baselines (single-channel for true contention)
        dict(name="wifi_only_ch1", policy="plain", topo_type="star", lte_mode="CSAT", num_wifi=4, num_lte=0, num_channels=1, wifi_channel_policy="single", sim_time_s=20.0),
        dict(name="lte_only_csat_ch1", policy="plain", topo_type="star", lte_mode="CSAT", num_wifi=0, num_lte=1, num_channels=1, wifi_channel_policy="single", sim_time_s=20.0),
        dict(name="lte_only_lbt_ch1", policy="plain", topo_type="star", lte_mode="LBT", num_wifi=0, num_lte=1, num_channels=1, wifi_channel_policy="single", sim_time_s=20.0),

        # Coexistence (1 channel) – fixed
        dict(name="coex_csat_fixed_duty50_ch1", policy="fixed", topo_type="star", lte_mode="CSAT", num_wifi=4, num_lte=1, num_channels=1, wifi_channel_policy="single", sim_time_s=20.0,
             fixed_action={"channel": 0, "duty": 0.50}),
        dict(name="coex_lbt_fixed_ch0_ch1", policy="fixed", topo_type="star", lte_mode="LBT", num_wifi=4, num_lte=1, num_channels=1, wifi_channel_policy="single", sim_time_s=20.0,
             fixed_action={"channel": 0}),

        # Coexistence – heuristic
        dict(name="coex_csat_heuristic_ch1", policy="heuristic", topo_type="star", lte_mode="CSAT", num_wifi=4, num_lte=1, num_channels=1, wifi_channel_policy="single", sim_time_s=20.0, control_interval_s=0.2),
        dict(name="coex_lbt_heuristic_ch1", policy="heuristic", topo_type="star", lte_mode="LBT", num_wifi=4, num_lte=1, num_channels=1, wifi_channel_policy="single", sim_time_s=20.0, control_interval_s=0.2),

        # Multi-channel – show carrier selection effect (Wi-Fi stays on ch0)
        dict(name="coex_csat_fixed_duty50_ch3", policy="fixed", topo_type="star", lte_mode="CSAT", num_wifi=4, num_lte=1, num_channels=3, wifi_channel_policy="single", sim_time_s=20.0,
             fixed_action={"channel": 0, "duty": 0.50}),
        dict(name="coex_lbt_fixed_ch0_ch3", policy="fixed", topo_type="star", lte_mode="LBT", num_wifi=4, num_lte=1, num_channels=3, wifi_channel_policy="single", sim_time_s=20.0,
             fixed_action={"channel": 0}),
        dict(name="coex_csat_heuristic_ch3", policy="heuristic", topo_type="star", lte_mode="CSAT", num_wifi=4, num_lte=1, num_channels=3, wifi_channel_policy="single", sim_time_s=20.0, control_interval_s=0.2),
        dict(name="coex_lbt_heuristic_ch3", policy="heuristic", topo_type="star", lte_mode="LBT", num_wifi=4, num_lte=1, num_channels=3, wifi_channel_policy="single", sim_time_s=20.0, control_interval_s=0.2),
    ]

    rows = []
    for c in cases:
        print(f"Running {c['name']} ...")
        rows.append(run_case(c))

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = os.path.join(OUT_DIR, f"report_cases_summary_{ts}.csv")

    fieldnames = list(rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"[saved] {out_csv}")


if __name__ == "__main__":
    main()
