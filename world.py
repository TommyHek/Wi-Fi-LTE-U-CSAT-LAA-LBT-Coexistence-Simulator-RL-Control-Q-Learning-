from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

from topology import Topology
from config import NOISE_FLOOR_DBM, CCA_SLOT_US


class World:
    """Simulation world.

    Notes:
    - This project is slot-level (CCA_SLOT_US) and keeps cumulative counters on nodes and channels.
    - For RL/metrics we also expose snapshot/delta helpers.
    """

    def __init__(self, nodes, channels, topology: Topology):
        self.nodes = list(nodes)
        self.channels = list(channels)
        self.topology = topology
        self.time_slots: int = 0

        self.nodes_by_id = {n.id: n for n in self.nodes}
        self.noise_floor_dbm = NOISE_FLOOR_DBM

        # Rolling event log (optional UI)
        self.event_log = deque(maxlen=200)

        # RL stability counters
        self._rl_last_action: dict[str, Any] | None = None
        self.rl_channel_switches: int = 0
        self.rl_duty_change_sum: float = 0.0

    # ---------------------------
    # Logging
    # ---------------------------
    def log_event(self, t_s: float, node_id: int | None, msg: str):
        nid = "-" if node_id is None else str(node_id)
        self.event_log.append(f"[{t_s:8.3f}s][N{nid}] {msg}")

    # ---------------------------
    # RL action bookkeeping
    # ---------------------------
    def update_action_diff(self, action: dict[str, Any]):
        """Track policy stability metrics.

        action keys (optional):
          - 'channel': int
          - 'duty': float
        """
        if self._rl_last_action is None:
            self._rl_last_action = dict(action)
            return

        # Channel switches
        if "channel" in action and "channel" in self._rl_last_action:
            if int(action["channel"]) != int(self._rl_last_action["channel"]):
                self.rl_channel_switches += 1

        # Duty change magnitude
        if "duty" in action and "duty" in self._rl_last_action:
            try:
                self.rl_duty_change_sum += abs(float(action["duty"]) - float(self._rl_last_action["duty"]))
            except Exception:
                pass

        self._rl_last_action = dict(action)

    def reset_rl_counters(self):
        self._rl_last_action = None
        self.rl_channel_switches = 0
        self.rl_duty_change_sum = 0.0

    # ---------------------------
    # Snapshot / window statistics
    # ---------------------------
    def snapshot(self) -> dict[str, Any]:
        """Capture cumulative counters needed for window/delta metrics."""
        node_snap = {}
        for n in self.nodes:
            node_snap[n.id] = {
                "success_bits": getattr(n, "success_bits", 0),
                "generated_bits": getattr(n, "generated_bits", 0),
                "failed_pkts": getattr(n, "failed_pkts", 0),
                "tx_attempts": getattr(n, "tx_attempts", 0),
                "tx_success": getattr(n, "tx_success", 0),
                "tx_fail": getattr(n, "tx_fail", 0),
                "retry_events": getattr(n, "retry_events", 0),
                "dropped_pkts": getattr(n, "dropped_pkts", 0),
                "queue_bits": getattr(n, "queue_bits", 0),
                "hol_delay_s": n.hol_delay_s(self.time_slots) if hasattr(n, "hol_delay_s") else 0.0,
                "label": getattr(n, "label", f"Node {n.id}"),
                "phy": getattr(n, "phy", "unknown"),
                "lte_flavor": getattr(n, "lte_flavor", None),
            }

        ch_snap = []
        for ch in self.channels:
            ch_snap.append(
                {
                    "busy_slots": ch.busy_slots,
                    "total_slots": ch.total_slots,
                    "busy_slots_wifi": getattr(ch, "busy_slots_wifi", 0),
                    "busy_slots_lte": getattr(ch, "busy_slots_lte", 0),
                    "busy_slots_lte_csat": getattr(ch, "busy_slots_lte_csat", 0),
                    "busy_slots_lte_lbt": getattr(ch, "busy_slots_lte_lbt", 0),
                }
            )

        return {
            "time_slots": self.time_slots,
            "node": node_snap,
            "channel": ch_snap,
            "rl_channel_switches": self.rl_channel_switches,
            "rl_duty_change_sum": self.rl_duty_change_sum,
        }

    @staticmethod
    def _delta(a: int | float, b: int | float) -> float:
        return float(b) - float(a)

    def window_stats(self, snap0: dict[str, Any], snap1: dict[str, Any], window_s: float) -> dict[str, Any]:
        """Compute window metrics between two snapshots."""
        dt = max(window_s, 1e-9)

        # Per-node throughputs (Mbps)
        wifi_tputs = {}
        lte_csat_tputs = {}
        lte_lbt_tputs = {}
        offered = {}

        wifi_attempts = wifi_fail = wifi_success = 0
        wifi_retry_events = wifi_drops = 0

        queue_bits_list = []
        hol_list = []

        for nid, n0 in snap0["node"].items():
            n1 = snap1["node"][nid]
            d_succ_bits = self._delta(n0["success_bits"], n1["success_bits"])
            d_gen_bits = self._delta(n0["generated_bits"], n1["generated_bits"])
            tput_mbps = (d_succ_bits / dt) / 1e6
            offered_mbps = (d_gen_bits / dt) / 1e6
            offered[int(nid)] = offered_mbps

            if n1["phy"] == "wifi":
                wifi_tputs[int(nid)] = tput_mbps
                wifi_attempts += int(self._delta(n0["tx_attempts"], n1["tx_attempts"]))
                wifi_fail += int(self._delta(n0["tx_fail"], n1["tx_fail"]))
                wifi_success += int(self._delta(n0["tx_success"], n1["tx_success"]))
                wifi_retry_events += int(self._delta(n0["retry_events"], n1["retry_events"]))
                wifi_drops += int(self._delta(n0["dropped_pkts"], n1["dropped_pkts"]))

                queue_bits_list.append(float(n1.get("queue_bits", 0.0)))
                hol_list.append(float(n1.get("hol_delay_s", 0.0)))

            elif n1["phy"] == "lte":
                if n1.get("lte_flavor") == "CSAT":
                    lte_csat_tputs[int(nid)] = tput_mbps
                elif n1.get("lte_flavor") == "LBT":
                    lte_lbt_tputs[int(nid)] = tput_mbps

        avg_wifi = sum(wifi_tputs.values()) / max(1, len(wifi_tputs))
        avg_lte_csat = sum(lte_csat_tputs.values()) / max(1, len(lte_csat_tputs)) if lte_csat_tputs else 0.0
        avg_lte_lbt = sum(lte_lbt_tputs.values()) / max(1, len(lte_lbt_tputs)) if lte_lbt_tputs else 0.0

        # Wi-Fi fail/retry rates
        wifi_fail_rate = (wifi_fail / max(1, wifi_attempts))
        wifi_retry_rate = (wifi_retry_events / max(1, wifi_attempts))

        # Channel busy ratio per channel (delta)
        busy_ratio = {}
        lte_occupancy = {}
        csat_occupancy = {}
        lbt_occupancy = {}
        for ch_idx in range(len(self.channels)):
            c0 = snap0["channel"][ch_idx]
            c1 = snap1["channel"][ch_idx]
            d_total = self._delta(c0["total_slots"], c1["total_slots"])
            d_busy = self._delta(c0["busy_slots"], c1["busy_slots"])
            d_lte = self._delta(c0["busy_slots_lte"], c1["busy_slots_lte"])
            d_csat = self._delta(c0["busy_slots_lte_csat"], c1["busy_slots_lte_csat"])
            d_lbt = self._delta(c0["busy_slots_lte_lbt"], c1["busy_slots_lte_lbt"])

            if d_total <= 0:
                busy_ratio[ch_idx] = 0.0
                lte_occupancy[ch_idx] = 0.0
                csat_occupancy[ch_idx] = 0.0
                lbt_occupancy[ch_idx] = 0.0
            else:
                busy_ratio[ch_idx] = float(d_busy / d_total)
                lte_occupancy[ch_idx] = float(d_lte / d_total)
                csat_occupancy[ch_idx] = float(d_csat / d_total)
                lbt_occupancy[ch_idx] = float(d_lbt / d_total)

        # Stability metrics (delta)
        d_switch = int(self._delta(snap0.get("rl_channel_switches", 0), snap1.get("rl_channel_switches", 0)))
        d_duty_change = float(self._delta(snap0.get("rl_duty_change_sum", 0.0), snap1.get("rl_duty_change_sum", 0.0)))

        # Queue metrics (end-of-window snapshot)
        queue_backlog_bits_avg = (sum(queue_bits_list) / max(1, len(queue_bits_list))) if queue_bits_list else 0.0
        hol_delay_s_avg = (sum(hol_list) / max(1, len(hol_list))) if hol_list else 0.0

        return {
            "avg_wifi_thr_Mbps": avg_wifi,
            "wifi_thr_per_node": wifi_tputs,
            "avg_lte_csat_thr_Mbps": avg_lte_csat,
            "avg_lte_lbt_thr_Mbps": avg_lte_lbt,
            "lte_csat_thr_per_node": lte_csat_tputs,
            "lte_lbt_thr_per_node": lte_lbt_tputs,
            "node_offered_per_node": offered,
            "wifi_tx_attempts": wifi_attempts,
            "wifi_fail_rate": wifi_fail_rate,
            "wifi_retry_rate": wifi_retry_rate,
            "wifi_drops": wifi_drops,
            "busy_ratio_per_channel": busy_ratio,
            "lte_occupancy_per_channel": lte_occupancy,
            "csat_occupancy_per_channel": csat_occupancy,
            "lbt_occupancy_per_channel": lbt_occupancy,
            "channel_switches": d_switch,
            "duty_change_sum": d_duty_change,
            "queue_backlog_bits_avg": queue_backlog_bits_avg,
            "hol_delay_s_avg": hol_delay_s_avg,
        }

    def now_s(self) -> float:
        return self.time_slots * CCA_SLOT_US * 1e-6
