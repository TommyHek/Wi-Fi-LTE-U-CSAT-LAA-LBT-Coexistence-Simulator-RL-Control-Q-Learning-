from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any


def _fmt_kv(d: dict[int, float] | dict[Any, float]) -> str:
    if not d:
        return ""
    items = sorted(d.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else str(kv[0]))
    return ";".join([f"{k}:{float(v):.6g}" for k, v in items])


@dataclass
class RLStepCSVLogger:
    path: str
    num_channels: int = 1

    def __post_init__(self):
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        self._fh = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = None
        self._header_written = False

    def _build_fieldnames(self, obs: dict[str, Any]) -> list[str]:
        # Fixed fields
        fields = [
            "step",
            "t_s",
            "lte_mode",
            "state_key",
            "next_state_key",
            "action_channel",
            "action_duty",
            "epsilon",
            "reward",
            "reward_ema",
            # Key KPIs
            "avg_wifi_thr_Mbps",
            "wifi_jain_fairness",
            "wifi_fail_rate",
            "wifi_retry_rate",
            "wifi_drops",
            "avg_lte_csat_thr_Mbps",
            "avg_lte_lbt_thr_Mbps",
            "busy_ratio_avg",
            "lte_occupancy_avg",
            "csat_sensed_busy_ratio_avg",
            "channel_switches",
            "duty_change_sum",
            "queue_backlog_Mbits_avg",
            "hol_delay_ms_avg",
            # Packed dicts
            "wifi_thr_per_node",
            "lte_csat_thr_per_node",
            "lte_lbt_thr_per_node",
        ]

        # Per-channel fields (explicit columns)
        for ch in range(self.num_channels):
            fields += [
                f"busy_ratio_ch{ch}",
                f"lte_occ_ch{ch}",
                f"csat_occ_ch{ch}",
                f"lbt_occ_ch{ch}",
            ]
        return fields

    def log_step(
        self,
        step: int,
        lte_mode: str,
        state_key,
        next_state_key,
        action: dict[str, Any],
        epsilon: float,
        reward: float,
        reward_ema: float | None,
        obs: dict[str, Any],
    ):
        if not self._header_written:
            fieldnames = self._build_fieldnames(obs)
            self._writer = csv.DictWriter(self._fh, fieldnames=fieldnames, extrasaction="ignore")
            self._writer.writeheader()
            self._header_written = True

        busy = obs.get("busy_ratio_per_channel", {}) or {}
        lte_occ = obs.get("lte_occupancy_per_channel", {}) or {}
        csat_occ = obs.get("csat_occupancy_per_channel", {}) or {}
        lbt_occ = obs.get("lbt_occupancy_per_channel", {}) or {}

        row = {
            "step": step,
            "t_s": float(obs.get("t_s", 0.0)),
            "lte_mode": lte_mode,
            "state_key": str(state_key),
            "next_state_key": str(next_state_key),
            "action_channel": action.get("channel", ""),
            "action_duty": action.get("duty", ""),
            "epsilon": float(epsilon),
            "reward": float(reward),
            "reward_ema": float(reward_ema) if reward_ema is not None else "",
            "avg_wifi_thr_Mbps": float(obs.get("avg_wifi_thr_Mbps", 0.0)),
            "wifi_jain_fairness": float(obs.get("wifi_jain_fairness", 0.0)),
            "wifi_fail_rate": float(obs.get("wifi_fail_rate", 0.0)),
            "wifi_retry_rate": float(obs.get("wifi_retry_rate", 0.0)),
            "wifi_drops": int(obs.get("wifi_drops", 0)),
            "avg_lte_csat_thr_Mbps": float(obs.get("avg_lte_csat_thr_Mbps", 0.0)),
            "avg_lte_lbt_thr_Mbps": float(obs.get("avg_lte_lbt_thr_Mbps", 0.0)),
            "busy_ratio_avg": float(obs.get("busy_ratio_avg", 0.0)),
            "lte_occupancy_avg": float(obs.get("lte_occupancy_avg", 0.0)),
            "csat_sensed_busy_ratio_avg": float(obs.get("csat_sensed_busy_ratio_avg", 0.0)),
            "channel_switches": int(obs.get("channel_switches", 0)),
            "duty_change_sum": float(obs.get("duty_change_sum", 0.0)),
            "queue_backlog_Mbits_avg": float(obs.get("queue_backlog_bits_avg", 0.0)) / 1e6,
            "hol_delay_ms_avg": float(obs.get("hol_delay_s_avg", 0.0)) * 1e3,
            "wifi_thr_per_node": _fmt_kv(obs.get("wifi_thr_per_node", {})),
            "lte_csat_thr_per_node": _fmt_kv(obs.get("lte_csat_thr_per_node", {})),
            "lte_lbt_thr_per_node": _fmt_kv(obs.get("lte_lbt_thr_per_node", {})),
        }

        for ch in range(self.num_channels):
            row[f"busy_ratio_ch{ch}"] = float(busy.get(ch, 0.0))
            row[f"lte_occ_ch{ch}"] = float(lte_occ.get(ch, 0.0))
            row[f"csat_occ_ch{ch}"] = float(csat_occ.get(ch, 0.0))
            row[f"lbt_occ_ch{ch}"] = float(lbt_occ.get(ch, 0.0))

        self._writer.writerow(row)
        self._fh.flush()

    def close(self):
        try:
            if self._fh:
                self._fh.close()
        except Exception:
            pass
