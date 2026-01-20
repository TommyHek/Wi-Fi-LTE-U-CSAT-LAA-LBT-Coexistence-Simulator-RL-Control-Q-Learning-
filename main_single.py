
from scenarios import build_world
from sim import run_sim_seconds
from nodes import WifiNode
from plot_topology import plot_topology
from plot_dynamic import LivePlot

def main():
    num_wifi = 4
    num_lte = 1
    topo_type = 'star'
    lte_mode = 'CSAT'  # 'CSAT' or 'LBT'
    sim_time = 10.0

    world = build_world(num_wifi=num_wifi,
                        num_lte=num_lte,
                        topo_type=topo_type,
                        lte_mode=lte_mode,
                        num_channels=3,
                        channel_policy="round_robin",
                        wifi_saturated=True)

    plot_topology(world, title=f"{topo_type}: {num_wifi} Wi-Fi + {num_lte} LTE ({lte_mode})")

    wifi_ids = [n.id for n in world.nodes if isinstance(n, WifiNode)]
    node_ids = [n.id for n in world.nodes]

    live = LivePlot(wifi_ids=wifi_ids, node_ids=node_ids)

    sim_time_s = run_sim_seconds(world, sim_time_s=sim_time,
                                 progress_callback=live.callback,
                                 cb_interval_slots=5000)

    print(f"Simulated time = {sim_time_s:.4f} s")
    for node in world.nodes:
        thr_bps = node.success_bits / sim_time_s
        tp_mbps = thr_bps / 1e6
        ttype = 'WiFi' if isinstance(node, WifiNode) else 'LTE'
        print(f"Node {node.id:2d} ({ttype}) throughput = {tp_mbps:.3f} Mbps, failed_pkts={node.failed_pkts}")

if __name__ == "__main__":
    main()
