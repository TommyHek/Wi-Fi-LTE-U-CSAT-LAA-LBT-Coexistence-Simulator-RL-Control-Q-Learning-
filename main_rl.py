
from __future__ import annotations

import copy
import os
from datetime import datetime

from scenarios import build_world
from plot_topology import plot_topology
from plot_dynamic import RLDashboard
from rl_env import CoexistenceEnv, RLConfig
from rl_agent import QLearningAgent
from rl_step_logger import RLStepCSVLogger


def build_action_space(num_channels: int, has_csat: bool):
    actions = []
    channels = list(range(num_channels))
    if has_csat:
        duties = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]
        for ch in channels:
            for d in duties:
                actions.append({"channel": ch, "duty": d})
    else:
        for ch in channels:
            actions.append({"channel": ch})
    return actions


def main():
    # Scenario (edit as needed)
    num_wifi = 4
    num_lte = 1
    topo_type = "star"     # 'star' / 'line' / 'grid'
    lte_mode = "CSAT"      # 'CSAT' / 'LBT'
    num_channels = 3
    channel_policy = "single"  # "single" or "round_robin"
    sim_time_s = 20.0

    # RL
    control_interval_s = 0.1   # 100 ms policy step
    alpha = 0.25
    gamma = 0.95
    epsilon = 0.25
    epsilon_decay = 0.9995

    world = build_world(
        num_wifi=num_wifi,
        num_lte=num_lte,
        topo_type=topo_type,
        lte_mode=lte_mode,
        num_channels=num_channels,
        channel_policy=channel_policy,
    )

    plot_topology(world, title=f"Topology: {num_wifi} Wi-Fi + {num_lte} LTE ({lte_mode})", show_snr_rings=True)

    wifi_ids = [n.id for n in world.nodes if n.phy == "wifi"]
    node_ids = [n.id for n in world.nodes]
    node_labels = {n.id: n.label for n in world.nodes}

    env = CoexistenceEnv(world, RLConfig(control_interval_s=control_interval_s))

    has_csat = any(getattr(n, "lte_flavor", None) == "CSAT" for n in world.nodes)
    actions = build_action_space(num_channels=num_channels, has_csat=has_csat)
    agent = QLearningAgent(actions=actions, alpha=alpha, gamma=gamma, epsilon=epsilon, epsilon_decay=epsilon_decay)

    dash = RLDashboard(
        wifi_ids=wifi_ids,
        node_ids=node_ids,
        node_labels=node_labels,
        num_channels=num_channels,
        channel_policy=channel_policy,
        fig_title="Wi-Fi/LTE coexistence with RL control",
    )

    # Step-by-step RL trace log (CSV)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_dir = os.path.join(os.getcwd(), "logs")
    log_path = os.path.join(log_dir, f"rl_trace_{lte_mode}_{ts}.csv")
    step_logger = RLStepCSVLogger(path=log_path, num_channels=num_channels)

    reward_ema = None
    ema_beta = 0.05  # EMA smoothing for logging

    steps = int(sim_time_s / control_interval_s)
    s = None
    best_reward = float('-inf')
    best_action = None
    best_t_s = 0.0
    best_obs = None

    for k in range(steps):
        # Build a compact discrete state (coarse bins)
        # State is derived from last observation; for the first step, assume idle
        if s is None:
            state_key = (0, 10, 0)  # (busy_bin, fairness_bin, fail_bin)
        else:
            busy_bin = int(min(10, max(0, round(s.get("busy_ratio_avg", 0.0) * 10))))
            fairness_bin = int(min(10, max(0, round(s.get("wifi_jain_fairness", 1.0) * 10))))
            fail_bin = int(min(10, max(0, round(s.get("wifi_fail_rate", 0.0) * 10))))
            state_key = (busy_bin, fairness_bin, fail_bin)

        a_idx, action = agent.select_action(state_key)
        obs, reward = env.step(action)
        if reward > best_reward:
            best_reward = reward
            best_action = dict(action)
            best_t_s = obs.get('t_s', 0.0)
            best_obs = copy.deepcopy(obs)

        # Next state
        busy_bin = int(min(10, max(0, round(obs.get("busy_ratio_avg", 0.0) * 10))))
        fairness_bin = int(min(10, max(0, round(obs.get("wifi_jain_fairness", 1.0) * 10))))
        fail_bin = int(min(10, max(0, round(obs.get("wifi_fail_rate", 0.0) * 10))))
        next_state_key = (busy_bin, fairness_bin, fail_bin)

        # Log state/action/reward for offline analysis
        eps_before = agent.epsilon
        reward_ema = reward if reward_ema is None else (1.0 - ema_beta) * reward_ema + ema_beta * reward
        step_logger.log_step(
            step=k,
            lte_mode=lte_mode,
            state_key=state_key,
            next_state_key=next_state_key,
            action=action,
            epsilon=eps_before,
            reward=reward,
            reward_ema=reward_ema,
            obs=obs,
        )

        done = (k == steps - 1)
        agent.update(state_key, a_idx, reward, next_state_key, done)
        agent.decay_epsilon()

        dash.update(obs, action, agent.epsilon)
        s = obs

    def _fmt_dict_mbps(d: dict) -> str:
        if not d:
            return "n/a"
        items = sorted(d.items(), key=lambda kv: kv[0])
        return ", ".join([f"{k}:{v:.3f}" for k, v in items])

    def _fmt_dict_ratio(d: dict) -> str:
        if not d:
            return "n/a"
        items = sorted(d.items(), key=lambda kv: kv[0])
        return ", ".join([f"ch{k}:{v:.3f}" for k, v in items])

    def _print_snapshot(title: str, obs: dict, action: dict | None):
        print(f"\n--- {title} ---")
        if obs is None:
            print("n/a")
            return

        t_s = float(obs.get("t_s", 0.0))
        r = float(obs.get("reward", float('nan')))
        print(f"time: {t_s:.3f} s")
        if action is not None:
            print(f"action: {action}")
        print(f"reward: {r:.3f}")

        # Throughput
        print("\n[Throughput (Mbps)]")
        print(f"  Wi-Fi avg: {float(obs.get('avg_wifi_thr_Mbps', 0.0)):.3f}")
        print(f"  Wi-Fi per-node: {_fmt_dict_mbps(obs.get('wifi_thr_per_node', {}))}")
        print(f"  LTE-U (CSAT) avg: {float(obs.get('avg_lte_csat_thr_Mbps', 0.0)):.3f}")
        print(f"  LTE-U (CSAT) per-node: {_fmt_dict_mbps(obs.get('lte_csat_thr_per_node', {}))}")
        print(f"  LAA (LBT) avg: {float(obs.get('avg_lte_lbt_thr_Mbps', 0.0)):.3f}")
        print(f"  LAA (LBT) per-node: {_fmt_dict_mbps(obs.get('lte_lbt_thr_per_node', {}))}")

        # Offered load (if present)
        offered = obs.get("node_offered_per_node", {})
        if offered:
            print("\n[Offered traffic (Mbps)]")
            print(f"  per-node: {_fmt_dict_mbps(offered)}")

        # Wi-Fi quality
        print("\n[Wi-Fi quality]")
        print(f"  Jain fairness: {float(obs.get('wifi_jain_fairness', 0.0)):.4f}")
        print(f"  fail rate: {float(obs.get('wifi_fail_rate', 0.0)):.4f}")
        print(f"  retry rate: {float(obs.get('wifi_retry_rate', 0.0)):.4f}")
        print(f"  tx attempts: {int(obs.get('wifi_tx_attempts', 0))}")
        print(f"  drops: {int(obs.get('wifi_drops', 0))}")

        # Channel / occupancy
        print("\n[Channel metrics]")
        print(f"  busy ratio per channel: {_fmt_dict_ratio(obs.get('busy_ratio_per_channel', {}))}")
        print(f"  LTE occupancy per channel: {_fmt_dict_ratio(obs.get('lte_occupancy_per_channel', {}))}")
        print(f"  CSAT occupancy per channel: {_fmt_dict_ratio(obs.get('csat_occupancy_per_channel', {}))}")
        print(f"  LBT occupancy per channel: {_fmt_dict_ratio(obs.get('lbt_occupancy_per_channel', {}))}")
        if 'busy_ratio_avg' in obs:
            print(f"  busy ratio avg: {float(obs.get('busy_ratio_avg', 0.0)):.3f}")
        if 'lte_occupancy_avg' in obs:
            print(f"  LTE occupancy avg: {float(obs.get('lte_occupancy_avg', 0.0)):.3f}")
        if 'csat_sensed_busy_ratio_avg' in obs:
            print(f"  CSAT sensed busy ratio avg (ED): {float(obs.get('csat_sensed_busy_ratio_avg', 0.0)):.3f}")

        # Queue / delay proxies
        q_bits = float(obs.get('queue_backlog_bits_avg', 0.0))
        hol_s = float(obs.get('hol_delay_s_avg', 0.0))
        print("\n[Queue / delay proxies]")
        print(f"  queue backlog avg: {q_bits/1e6:.3f} Mbits")
        print(f"  HOL delay avg: {hol_s*1e3:.3f} ms")

        # Policy stability (within this control interval)
        print("\n[Policy stability]")
        print(f"  channel switches (this step): {int(obs.get('channel_switches', 0))}")
        print(f"  duty change sum |Δduty| (this step): {float(obs.get('duty_change_sum', 0.0)):.3f}")

    print('\n=== RL run summary ===')
    print(f"scenario: topo={topo_type}, lte_mode={lte_mode}, num_wifi={num_wifi}, num_lte={num_lte}, num_channels={num_channels}, wifi_channel_policy={channel_policy}")
    print(f"RL: control_interval_s={control_interval_s}, steps={steps}, alpha={alpha}, gamma={gamma}, epsilon_init={epsilon}, epsilon_final={agent.epsilon:.4f}, epsilon_decay={epsilon_decay}")

    _print_snapshot("Best-by-reward step", best_obs, best_action)
    _print_snapshot("Final step", s, None)

    # Greedy action for the last observed state
    print("\n[Greedy action]")
    if s is not None:
        busy_bin = int(min(10, max(0, round(s.get("busy_ratio_avg", 0.0) * 10))))
        fairness_bin = int(min(10, max(0, round(s.get("wifi_jain_fairness", 1.0) * 10))))
        fail_bin = int(min(10, max(0, round(s.get("wifi_fail_rate", 0.0) * 10))))
        state_key = (busy_bin, fairness_bin, fail_bin)
        agent._ensure_state(state_key)
        qs = agent.Q[state_key]
        greedy_idx = int(max(range(len(qs)), key=lambda i: qs[i]))
        print(f"last_state_bins: {state_key}")
        print(f"greedy_action: {actions[greedy_idx]}")
        print(f"Q(last_state, greedy_action): {qs[greedy_idx]:.3f}")
    else:
        print("n/a")
    # Close RL trace log
    step_logger.close()
    print(f"\n[RL trace log saved] {log_path}")

    # Keep plots open
    import matplotlib.pyplot as plt
    plt.ioff()
    plt.show()


if __name__ == "__main__":
    main()