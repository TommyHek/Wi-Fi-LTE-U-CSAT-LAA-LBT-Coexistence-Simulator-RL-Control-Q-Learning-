
from __future__ import annotations

from channel import Transmission
from world import World
from config import CCA_SLOT_US
from nodes import WifiNode, LteCsatNode, LteLbtNode


def run_sim_seconds(world, sim_time_s: float, progress_callback=None, cb_interval_slots: int = 10000):
    num_slots = int(sim_time_s / (CCA_SLOT_US * 1e-6))
    return run_sim(world, num_slots, progress_callback, cb_interval_slots)


def run_sim(world: World, num_slots: int, progress_callback=None, cb_interval_slots: int = 10000):
    for slot in range(num_slots):
        world.time_slots += 1

        # 1) nodes propose new transmissions
        new_txs_per_ch = {i: [] for i in range(len(world.channels))}
        for node in world.nodes:
            info = node.step(world)
            if info is None:
                continue
            ch_idx = node.channel_idx
            tx = Transmission(
                tx_node=info["tx_node"],
                tx_id=info["tx_node"].id,
                rx_id=info["rx_id"],
                tx_power_dbm=info["tx_power_dbm"],
                remaining_slots=int(info["duration_slots"]),
                phy=info["phy"],
                payload_bits=int(info["payload_bits"]),
                req_sinr_db=float(info["req_sinr_db"]),
            )
            new_txs_per_ch[ch_idx].append(tx)

        # 2) inject into channels
        for ch_idx, txs in new_txs_per_ch.items():
            if not txs:
                continue
            world.channels[ch_idx].active_txs.extend(txs)

        # 3) advance channels by one slot and deliver results
        for ch in world.channels:
            results = ch.step_slot()
            for tx, success in results:
                tx.tx_node.on_tx_result(tx, success)

        # 4) callback
        if progress_callback and (slot % cb_interval_slots == 0) and slot > 0:
            sim_time_s = slot * CCA_SLOT_US * 1e-6
            metrics = compute_instant_metrics(world, sim_time_s)
            progress_callback(slot, world, metrics)

    sim_time_s = num_slots * CCA_SLOT_US * 1e-6
    return sim_time_s


def compute_instant_metrics(world: World, sim_time_s: float):
    wifi_thr_per_node = {}
    lte_csat_thr_per_node = {}
    lte_lbt_thr_per_node = {}
    node_offered_per_node = {}

    for n in world.nodes:
        thr_bps = n.success_bits / sim_time_s if sim_time_s > 0 else 0.0
        offered_bps = n.generated_bits / sim_time_s if sim_time_s > 0 else 0.0

        if isinstance(n, WifiNode):
            wifi_thr_per_node[n.id] = thr_bps / 1e6
        elif isinstance(n, LteCsatNode):
            lte_csat_thr_per_node[n.id] = thr_bps / 1e6
        elif isinstance(n, LteLbtNode):
            lte_lbt_thr_per_node[n.id] = thr_bps / 1e6

        node_offered_per_node[n.id] = offered_bps / 1e6

    avg_wifi_thr = (sum(wifi_thr_per_node.values()) / len(wifi_thr_per_node)
                    if wifi_thr_per_node else 0.0)
    avg_lte_csat_thr = (sum(lte_csat_thr_per_node.values()) / len(lte_csat_thr_per_node)
                        if lte_csat_thr_per_node else 0.0)
    avg_lte_lbt_thr = (sum(lte_lbt_thr_per_node.values()) / len(lte_lbt_thr_per_node)
                       if lte_lbt_thr_per_node else 0.0)

    return {
        "avg_wifi_thr_Mbps": avg_wifi_thr,
        "wifi_thr_per_node": wifi_thr_per_node,
        "avg_lte_csat_thr_Mbps": avg_lte_csat_thr,
        "avg_lte_lbt_thr_Mbps": avg_lte_lbt_thr,
        "lte_csat_thr_per_node": lte_csat_thr_per_node,
        "lte_lbt_thr_per_node": lte_lbt_thr_per_node,
        "node_offered_per_node": node_offered_per_node,
    }
