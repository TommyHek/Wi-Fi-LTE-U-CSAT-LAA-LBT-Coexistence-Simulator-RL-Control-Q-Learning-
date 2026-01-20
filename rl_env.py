from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import CCA_SLOT_US
from sim import run_sim
from rl_metrics import jain_fairness, compute_reward, RewardWeights
from nodes import LteCsatNode, LteLbtNode, WifiNode
from world import World


def _slots_from_seconds(dt_s: float) -> int:
    # slot duration = CCA_SLOT_US microseconds
    return max(1, int(dt_s / (CCA_SLOT_US * 1e-6)))


@dataclass
class RLConfig:
    control_interval_s: float = 0.1
    reward_weights: RewardWeights = field(default_factory=RewardWeights)


class CoexistenceEnv:
    """Light-weight RL wrapper around the slot simulator.

    Action:
      - {'channel': int, 'duty': float (optional)}
        * channel: selected LTE channel index (applied to CSAT and LBT nodes)
        * duty: CSAT duty-cycle override (only applied to CSAT nodes)

    Observation:
      - window-level metrics from World.window_stats() plus a few derived fields
        (e.g., Jain fairness, avg busy ratio)
    """

    def __init__(self, world: World, cfg: RLConfig):
        self.world = world
        self.cfg = cfg

        self.wifi_nodes = [n for n in self.world.nodes if isinstance(n, WifiNode)]
        self.lte_csat_nodes = [n for n in self.world.nodes if isinstance(n, LteCsatNode)]
        self.lte_lbt_nodes = [n for n in self.world.nodes if isinstance(n, LteLbtNode)]

        self._t_s = 0.0

    @property
    def t_s(self) -> float:
        return self._t_s

    def apply_action(self, action: dict[str, Any]):
        # stability counters (channel switches, duty deltas) are tracked in World
        self.world.update_action_diff(action)

        ch = action.get("channel", None)
        duty = action.get("duty", None)

        # Apply channel to all LTE nodes (CSAT + LBT)
        if ch is not None:
            for n in self.lte_csat_nodes:
                n.set_rl(channel=int(ch))
            for n in self.lte_lbt_nodes:
                n.set_rl(channel=int(ch))

        # Apply duty only to CSAT nodes
        if duty is not None:
            for n in self.lte_csat_nodes:
                n.set_rl(duty=float(duty))

    def observe(self, window_metrics: dict[str, Any]) -> dict[str, Any]:
        # Jain fairness on Wi-Fi per-node throughput
        wifi_tputs = list(window_metrics.get("wifi_thr_per_node", {}).values())
        window_metrics["wifi_jain_fairness"] = jain_fairness(wifi_tputs)

        # Avg busy ratio across channels (for compact state representations)
        busy = window_metrics.get("busy_ratio_per_channel", {})
        window_metrics["busy_ratio_avg"] = (sum(busy.values()) / len(busy)) if busy else 0.0

        # Avg LTE occupancy across channels
        occ = window_metrics.get("lte_occupancy_per_channel", {})
        window_metrics["lte_occupancy_avg"] = (sum(occ.values()) / len(occ)) if occ else 0.0

        # CSAT local sensing (energy detect) busy ratio
        if self.lte_csat_nodes:
            # LteCsatNode tracks last sensing window ratio as last_sense_busy_ratio
            vals = [float(getattr(n, "last_sense_busy_ratio", 0.0)) for n in self.lte_csat_nodes]
            window_metrics["csat_sensed_busy_ratio_avg"] = sum(vals) / len(vals)
        else:
            window_metrics["csat_sensed_busy_ratio_avg"] = 0.0

        return window_metrics

    def step(self, action: dict[str, Any]) -> tuple[dict[str, Any], float]:
        """Run one control interval and return (obs, reward)."""
        snap0 = self.world.snapshot()

        self.apply_action(action)

        slots = _slots_from_seconds(self.cfg.control_interval_s)
        run_sim(self.world, slots, progress_callback=None)

        self._t_s = self.world.now_s()

        snap1 = self.world.snapshot()
        metrics = self.world.window_stats(snap0, snap1, window_s=self.cfg.control_interval_s)
        obs = self.observe(metrics)

        reward = compute_reward(obs, self.cfg.reward_weights)

        # Add reward/time for plotting convenience
        obs["reward"] = reward
        obs["t_s"] = self._t_s

        return obs, reward
