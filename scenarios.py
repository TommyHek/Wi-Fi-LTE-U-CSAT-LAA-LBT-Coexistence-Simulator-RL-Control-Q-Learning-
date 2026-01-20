
import math
import numpy as np
import random

from topology import Topology
from channel import Channel
from nodes import WifiNode, LteCsatNode, LteLbtNode
from world import World
from config import (
    WIFI_LINK_DISTANCE_M, LTE_LINK_DISTANCE_M, RX_OFFSET_JITTER_M,
    RNG_SEED,
)

random.seed(RNG_SEED)

RX_ID_OFFSET = 10000

def _add_receiver(positions: dict[int, tuple[float, float]], tx_id: int,
                  base_dist_m: float, jitter_m: float = RX_OFFSET_JITTER_M) -> int:
    x, y = positions[tx_id]
    ang = random.random() * 2.0 * math.pi
    dist = max(1.0, random.gauss(base_dist_m, jitter_m))
    rx_id = tx_id + RX_ID_OFFSET
    positions[rx_id] = (x + dist * math.cos(ang), y + dist * math.sin(ang))
    return rx_id

def make_positions(num_wifi: int, num_lte: int, topo_type: str):
    positions = {}
    nid = 0

    topo_type = topo_type.lower()

    if topo_type == 'star':
        # LTE at center
        for _ in range(num_lte):
            positions[nid] = (0.0, 0.0)
            nid += 1
        # Wi-Fi APs on a ring
        radius = 50.0
        for k in range(num_wifi):
            angle = 2 * np.pi * k / max(1, num_wifi)
            x = radius * np.cos(angle)
            y = radius * np.sin(angle)
            positions[nid] = (float(x), float(y))
            nid += 1

    elif topo_type == 'line':
        spacing = 40.0
        x = 0.0
        for _ in range(num_lte):
            positions[nid] = (x, 0.0)
            x += spacing
            nid += 1
        for _ in range(num_wifi):
            positions[nid] = (x, 0.0)
            x += spacing
            nid += 1
    else:
        raise ValueError(f"Unknown topo_type: {topo_type}")

    return positions

def build_world(num_wifi: int, num_lte: int, topo_type: str,
                lte_mode: str = 'CSAT', num_channels: int = 1,
                wifi_saturated: bool = True,
                channel_policy: str = "single"):
    """
    lte_mode: 'CSAT' or 'LBT' (case-insensitive)
    channel_policy:
      - 'single': all nodes start on channel 0
      - 'round_robin': spread Wi-Fi nodes across channels
    """
    positions = make_positions(num_wifi, num_lte, topo_type)

    # Add virtual receivers for each transmitter (enables hidden-node / link-SNR effects)
    node_ids = sorted([i for i in positions.keys() if i < 10000])
    for nid in node_ids[:num_lte]:
        _add_receiver(positions, nid, LTE_LINK_DISTANCE_M)
    for nid in node_ids[num_lte:]:
        _add_receiver(positions, nid, WIFI_LINK_DISTANCE_M)

    topo = Topology(positions)
    channels = [Channel(ch_idx=i, topo=topo) for i in range(num_channels)]

    nodes = []
    lte_mode_u = lte_mode.upper()

    for idx, nid in enumerate(node_ids):
        rx_id = nid + RX_ID_OFFSET
        if idx < num_lte:
            if lte_mode_u == "CSAT":
                node = LteCsatNode(nid, channel_idx=0, topo=topo)
            elif lte_mode_u == "LBT":
                node = LteLbtNode(nid, channel_idx=0, topo=topo)
            else:
                raise ValueError(f"Unknown lte_mode: {lte_mode}")
        else:
            # Wi-Fi
            ch_idx = 0
            if channel_policy.lower() == "round_robin" and num_channels > 1:
                ch_idx = (nid - num_lte) % num_channels
            node = WifiNode(nid, channel_idx=ch_idx, topo=topo, saturated=wifi_saturated)
        node.rx_id = rx_id
        nodes.append(node)

    return World(nodes=nodes, channels=channels, topology=topo)
