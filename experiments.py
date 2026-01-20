
import pandas as pd
import numpy as np
from sim import run_sim
from scenarios import build_world
from nodes import WifiNode

def jain_fairness(x):
    x = np.asarray(x, dtype=float)
    if len(x) == 0 or np.all(x == 0):
        return 0.0
    num = (x.sum())**2
    den = len(x) * (x**2).sum()
    return float(num / den)

def collect_node_metrics(world, sim_time_s, topo_type, num_wifi, num_lte, lte_mode):
    rows = []
    for node in world.nodes:
        thr_bps = node.success_bits / sim_time_s
        rows.append({
            'node_id': node.id,
            'type': 'wifi' if isinstance(node, WifiNode) else 'lte',
            'throughput_Mbps': thr_bps / 1e6,
            'failed_pkts': node.failed_pkts,
            'topology': topo_type,
            'num_wifi': num_wifi,
            'num_lte': num_lte,
            'lte_mode': lte_mode,
        })
    return pd.DataFrame(rows)

def aggregate_metrics(df_nodes):
    wifi = df_nodes[df_nodes['type'] == 'wifi']
    lte = df_nodes[df_nodes['type'] == 'lte']

    wifi_thr = wifi['throughput_Mbps'].values
    lte_thr = lte['throughput_Mbps'].values

    agg = {
        'avg_wifi_thr': wifi_thr.mean() if len(wifi_thr) else 0.0,
        'min_wifi_thr': wifi_thr.min() if len(wifi_thr) else 0.0,
        'jfi_wifi': jain_fairness(wifi_thr) if len(wifi_thr) else 0.0,
        'sum_lte_thr': lte_thr.sum() if len(lte_thr) else 0.0,
    }
    meta = df_nodes[['topology', 'num_wifi', 'num_lte', 'lte_mode']].iloc[0].to_dict()
    agg.update(meta)
    return agg

def run_experiments():
    configs = []
    for topo_type in ['star', 'line']:
        for lte_mode in ['CSAT', 'LBT']:
            for num_wifi in [1, 2, 4, 8]:
                for num_lte in [1, 2, 3]:
                    world = build_world(num_wifi, num_lte, topo_type, lte_mode,
                                        num_channels=3, channel_policy="round_robin",
                                        wifi_saturated=True)
                    sim_time_s = run_sim(world, num_slots=400_000)  # ~3.6s
                    df_nodes = collect_node_metrics(world, sim_time_s, topo_type, num_wifi, num_lte, lte_mode)
                    configs.append(aggregate_metrics(df_nodes))

    df_agg = pd.DataFrame(configs)
    df_agg.to_csv('results_summary.csv', index=False)
    return df_agg

if __name__ == "__main__":
    print(run_experiments())
