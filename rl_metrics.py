
from __future__ import annotations

from dataclasses import dataclass


def jain_fairness(values) -> float:
    """Jain's fairness index. values: iterable of >=0."""
    xs = [max(0.0, float(v)) for v in values]
    if not xs:
        return 1.0
    s1 = sum(xs)
    s2 = sum(v * v for v in xs)
    if s2 <= 0.0:
        return 1.0
    n = len(xs)
    return (s1 * s1) / (n * s2)


@dataclass
class RewardWeights:
    wifi_tput: float = 1.0
    lte_tput: float = 0.1
    fairness: float = 1.0
    wifi_fail_penalty: float = 10.0
    wifi_retry_penalty: float = 1.0
    queue_backlog_penalty: float = 0.0
    hol_delay_penalty: float = 0.0
    channel_switch_penalty: float = 0.5
    duty_change_penalty: float = 0.2


def compute_reward(metrics: dict, weights: RewardWeights) -> float:
    """Default reward for coexistence control.

    Intuition:
    - Maximize Wi-Fi average throughput with fairness
    - Keep some LTE throughput (small positive weight)
    - Penalize Wi-Fi decode failures/retries (proxy for DCF pain)
    - Penalize unstable policies (channel switches and duty oscillation)
    - Optionally penalize queue backlog / HOL delay if enabled
    """
    wifi_avg = float(metrics.get("avg_wifi_thr_Mbps", 0.0))
    lte_avg = float(metrics.get("avg_lte_csat_thr_Mbps", 0.0)) + float(metrics.get("avg_lte_lbt_thr_Mbps", 0.0))
    fairness = float(metrics.get("wifi_jain_fairness", 1.0))
    fail_rate = float(metrics.get("wifi_fail_rate", 0.0))
    retry_rate = float(metrics.get("wifi_retry_rate", 0.0))
    q_bits = float(metrics.get("queue_backlog_bits_avg", 0.0))
    hol_s = float(metrics.get("hol_delay_s_avg", 0.0))
    switches = float(metrics.get("channel_switches", 0.0))
    duty_change = float(metrics.get("duty_change_sum", 0.0))

    r = 0.0
    r += weights.wifi_tput * wifi_avg
    r *= (weights.fairness * fairness)  # couple throughput and fairness
    r += weights.lte_tput * lte_avg
    r -= weights.wifi_fail_penalty * fail_rate
    r -= weights.wifi_retry_penalty * retry_rate
    r -= weights.channel_switch_penalty * switches
    r -= weights.duty_change_penalty * duty_change

    # Optional queue penalties (scaled to be comparable)
    if weights.queue_backlog_penalty != 0.0:
        r -= weights.queue_backlog_penalty * (q_bits / 1e6)  # Mbits
    if weights.hol_delay_penalty != 0.0:
        r -= weights.hol_delay_penalty * (hol_s * 1000.0)    # ms

    return float(r)
