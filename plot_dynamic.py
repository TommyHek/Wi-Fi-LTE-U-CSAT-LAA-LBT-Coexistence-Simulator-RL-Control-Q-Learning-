
import matplotlib.pyplot as plt

from config import CCA_SLOT_US


class LivePlot:
    """Legacy 2-panel live plot (non-RL)."""
    def __init__(self, wifi_ids, node_ids, node_labels=None, fig_title: str = "Wi-Fi/LTE Coexistence"):
        self.wifi_ids = list(wifi_ids)
        self.node_ids = list(node_ids)
        self.node_labels = node_labels or {nid: f"Node {nid}" for nid in node_ids}

        self.times = []
        self.avg_wifi_thr = []
        self.wifi_thr_history = {wid: [] for wid in self.wifi_ids}
        self.node_offered_history = {nid: [] for nid in self.node_ids}

        self.fig, (self.ax1, self.ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
        self.fig.suptitle(fig_title)
        self.fig.tight_layout()
        plt.ion()

    def callback(self, slot, world, metrics):
        t = slot * CCA_SLOT_US * 1e-6
        self.times.append(t)

        self.avg_wifi_thr.append(metrics.get('avg_wifi_thr_Mbps', 0.0))
        wifi_thr_per_node = metrics.get('wifi_thr_per_node', {})
        node_offered_per_node = metrics.get('node_offered_per_node', {})

        for wid in self.wifi_ids:
            self.wifi_thr_history[wid].append(wifi_thr_per_node.get(wid, 0.0))
        for nid in self.node_ids:
            self.node_offered_history[nid].append(node_offered_per_node.get(nid, 0.0))

        self.ax1.clear()
        self.ax1.plot(self.times, self.avg_wifi_thr, label='Avg Wi-Fi', linewidth=2)
        for wid, ys in self.wifi_thr_history.items():
            self.ax1.plot(self.times, ys, linestyle='--', label=f'Wi-Fi {wid}')
        self.ax1.set_ylabel('Throughput (Mbps)')
        self.ax1.set_title('Wi-Fi throughput (avg + per-node)')
        self.ax1.legend(loc='upper right', ncol=2)
        self.ax1.grid(True)

        self.ax2.clear()
        for nid, ys in self.node_offered_history.items():
            self.ax2.plot(self.times, ys, label=self.node_labels.get(nid, f'Node {nid}'))
        self.ax2.set_xlabel('Time (s)')
        self.ax2.set_ylabel('Offered traffic (Mbps)')
        self.ax2.set_title('Offered traffic (per node)')
        self.ax2.legend(loc='upper right', ncol=2)
        self.ax2.grid(True)

        self.fig.tight_layout()
        plt.pause(0.01)


class RLDashboard:
    """RL-focused dashboard with required coexistence metrics."""
    def __init__(self, wifi_ids, node_ids, node_labels=None, num_channels: int = 1, channel_policy=None, fig_title: str = "Wi-Fi/LTE Coexistence + RL"):
        self.wifi_ids = list(wifi_ids)
        self.node_ids = list(node_ids)
        self.node_labels = dict(node_labels) if node_labels is not None else {nid: f"Node {nid}" for nid in node_ids}
        self.num_channels = int(num_channels)
        self.channel_policy = channel_policy

        self.times = []
        self.reward = []
        self.reward_ema = []
        self.ema_alpha = 0.05

        # Throughput histories
        self.wifi_avg = []
        self.lte_csat_avg = []
        self.lte_lbt_avg = []
        self.wifi_tputs = {wid: [] for wid in self.wifi_ids}
        self.offered = {nid: [] for nid in self.node_ids}

        # Requested metrics
        self.fairness = []
        self.wifi_fail_rate = []
        self.wifi_retry_rate = []
        self.busy_ratio = {ch: [] for ch in range(self.num_channels)}
        self.lte_occ = {ch: [] for ch in range(self.num_channels)}
        self.csat_occ = {ch: [] for ch in range(self.num_channels)}
        self.lbt_occ = {ch: [] for ch in range(self.num_channels)}
        self.switches = []
        self.duty_change = []
        self.queue_bits = []
        self.hol_ms = []

        # Actions
        self.act_channel = []
        self.act_duty = []
        self.epsilon = []

        self.fig, axes = plt.subplots(5, 1, figsize=(12, 14), sharex=True)
        self.fig.suptitle(fig_title)
        self.ax_tput, self.ax_offer, self.ax_rl, self.ax_ch, self.ax_q = axes
        plt.ion()
        self.fig.tight_layout()

    def update(self, obs: dict, action: dict, epsilon: float):
        t = float(obs.get("t_s", 0.0))
        self.times.append(t)

        r = float(obs.get("reward", 0.0))
        self.reward.append(r)
        if not self.reward_ema:
            self.reward_ema.append(r)
        else:
            self.reward_ema.append(self.ema_alpha * r + (1.0 - self.ema_alpha) * self.reward_ema[-1])

        self.wifi_avg.append(float(obs.get("avg_wifi_thr_Mbps", 0.0)))
        self.lte_csat_avg.append(float(obs.get("avg_lte_csat_thr_Mbps", 0.0)))
        self.lte_lbt_avg.append(float(obs.get("avg_lte_lbt_thr_Mbps", 0.0)))

        wifi_t = obs.get("wifi_thr_per_node", {})
        for wid in self.wifi_ids:
            self.wifi_tputs[wid].append(float(wifi_t.get(wid, 0.0)))

        off = obs.get("node_offered_per_node", {})
        for nid in self.node_ids:
            self.offered[nid].append(float(off.get(nid, 0.0)))

        self.fairness.append(float(obs.get("wifi_jain_fairness", 1.0)))
        self.wifi_fail_rate.append(float(obs.get("wifi_fail_rate", 0.0)))
        self.wifi_retry_rate.append(float(obs.get("wifi_retry_rate", 0.0)))

        br = obs.get("busy_ratio_per_channel", {})
        lo = obs.get("lte_occupancy_per_channel", {})
        co = obs.get("csat_occupancy_per_channel", {})
        bo = obs.get("lbt_occupancy_per_channel", {})
        for ch in range(self.num_channels):
            self.busy_ratio[ch].append(float(br.get(ch, 0.0)))
            self.lte_occ[ch].append(float(lo.get(ch, 0.0)))
            self.csat_occ[ch].append(float(co.get(ch, 0.0)))
            self.lbt_occ[ch].append(float(bo.get(ch, 0.0)))

        self.switches.append(float(obs.get("channel_switches", 0.0)))
        self.duty_change.append(float(obs.get("duty_change_sum", 0.0)))
        self.queue_bits.append(float(obs.get("queue_backlog_bits_avg", 0.0)))
        self.hol_ms.append(float(obs.get("hol_delay_s_avg", 0.0)) * 1000.0)

        self.act_channel.append(float(action.get("channel", 0)))
        self.act_duty.append(float(action.get("duty", 0.0)) if "duty" in action else float("nan"))
        self.epsilon.append(float(epsilon))

        self._redraw()

    def _redraw(self):
        # 1) Throughput
        self.ax_tput.clear()
        self.ax_tput.plot(self.times, self.wifi_avg, label="Avg Wi-Fi (Mbps)", linewidth=2)
        for wid, ys in self.wifi_tputs.items():
            self.ax_tput.plot(self.times, ys, linestyle="--", label=f"Wi-Fi {wid}")
        self.ax_tput.plot(self.times, self.lte_csat_avg, label="Avg LTE-U (CSAT)", linewidth=2)
        self.ax_tput.plot(self.times, self.lte_lbt_avg, label="Avg LAA (LBT)", linewidth=2)
        self.ax_tput.set_ylabel("Mbps")
        self.ax_tput.set_title("Throughput")
        self.ax_tput.grid(True)
        self.ax_tput.legend(loc="upper right", ncol=3)

        # 2) Offered traffic (per node, labeled by RAT)
        self.ax_offer.clear()
        for nid, ys in self.offered.items():
            self.ax_offer.plot(self.times, ys, label=self.node_labels.get(nid, f"Node {nid}"))
        self.ax_offer.set_ylabel("Mbps")
        self.ax_offer.set_title("Offered traffic (per node)")
        self.ax_offer.grid(True)
        self.ax_offer.legend(loc="upper right", ncol=3)

        # 3) RL metrics
        self.ax_rl.clear()
        self.ax_rl.plot(self.times, self.reward, label="Reward", linewidth=1)
        self.ax_rl.plot(self.times, self.reward_ema, label="Reward (EMA)", linewidth=2)
        self.ax_rl.plot(self.times, self.fairness, label="Jain fairness (Wi-Fi)", linewidth=2)
        self.ax_rl.plot(self.times, self.wifi_fail_rate, label="Wi-Fi fail rate", linewidth=1)
        self.ax_rl.plot(self.times, self.wifi_retry_rate, label="Wi-Fi retry rate", linewidth=1)
        self.ax_rl.set_ylabel("value")
        self.ax_rl.set_title("RL & Wi-Fi quality metrics")
        self.ax_rl.grid(True)
        self.ax_rl.legend(loc="upper right", ncol=3)

        # 4) Channel occupancy + actions
        self.ax_ch.clear()
        for ch in range(self.num_channels):
            self.ax_ch.plot(self.times, self.busy_ratio[ch], label=f"Busy ratio ch{ch}", linewidth=1)
        for ch in range(self.num_channels):
            self.ax_ch.plot(self.times, self.lte_occ[ch], linestyle="--", label=f"LTE occ ch{ch}", linewidth=1)

        # Actions on secondary axis
        ax2 = self.ax_ch.twinx()
        ax2.plot(self.times, self.act_channel, label="Action: channel", linewidth=2)
        ax2.plot(self.times, self.act_duty, label="Action: duty", linewidth=2)

        self.ax_ch.set_ylabel("ratio")
        ax2.set_ylabel("action value")
        self.ax_ch.set_title("Channel metrics & RL actions")
        self.ax_ch.grid(True)

        # Merge legends
        lines1, labels1 = self.ax_ch.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        self.ax_ch.legend(lines1 + lines2, labels1 + labels2, loc="upper right", ncol=3)

        # 5) Queue / delay / stability
        self.ax_q.clear()
        self.ax_q.plot(self.times, [b / 1e6 for b in self.queue_bits], label="Queue backlog avg (Mbits)", linewidth=2)
        self.ax_q.plot(self.times, self.hol_ms, label="HOL delay avg (ms)", linewidth=2)
        self.ax_q.plot(self.times, self.switches, label="Channel switches (per step)", linewidth=1)
        self.ax_q.plot(self.times, self.duty_change, label="Duty change |Δ| (per step)", linewidth=1)
        self.ax_q.plot(self.times, self.epsilon, label="epsilon", linewidth=1)
        self.ax_q.set_xlabel("Time (s)")
        self.ax_q.set_ylabel("value")
        self.ax_q.set_title("Queue/Delay proxies & policy stability")
        self.ax_q.grid(True)
        self.ax_q.legend(loc="upper right", ncol=3)

        self.fig.tight_layout()
        plt.pause(0.01)