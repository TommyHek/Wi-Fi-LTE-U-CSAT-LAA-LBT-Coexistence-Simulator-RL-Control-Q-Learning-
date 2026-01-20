
import math
import matplotlib.pyplot as plt

from config import (
    WIFI_TX_POWER_DBM,
    NOISE_FLOOR_DBM,
    REFERENCE_DISTANCE_M,
    REFERENCE_LOSS_DB,
    PATHLOSS_EXPONENT,
)

from nodes import WifiNode, LteCsatNode, LteLbtNode


def _snr_ring_radius_m(tx_power_dbm: float, snr_db: float) -> float:
    """
    Approximate distance where SNR equals snr_db under log-distance pathloss model
    (ignoring shadowing). Used for visualization only.
    """
    pr_dbm = NOISE_FLOOR_DBM + snr_db
    pl_db = tx_power_dbm - pr_dbm
    # PL(d) = PL(d0) + 10*n*log10(d/d0)
    # => d = d0 * 10^((PL-PL(d0))/(10*n))
    d = REFERENCE_DISTANCE_M * (10.0 ** ((pl_db - REFERENCE_LOSS_DB) / (10.0 * PATHLOSS_EXPONENT)))
    return max(0.1, float(d))


def plot_topology(world, title: str = "Topology", show_snr_rings: bool = True,
                  snr_thresholds_db=(25.0, 15.0, 5.0)):
    topo = world.topology

    xs = []
    ys = []
    colors = []
    labels = []

    for n in world.nodes:
        x, y = topo.positions[n.id]
        xs.append(x)
        ys.append(y)
        if isinstance(n, WifiNode):
            colors.append("tab:blue")
            labels.append(f"Wi-Fi {n.id}")
        elif isinstance(n, LteCsatNode):
            colors.append("tab:red")
            labels.append(f"LTE-U {n.id}")
        elif isinstance(n, LteLbtNode):
            colors.append("tab:orange")
            labels.append(f"LAA {n.id}")
        else:
            colors.append("k")
            labels.append(f"Node {n.id}")

    fig, ax = plt.subplots(figsize=(8, 6))
    fig.suptitle(title)

    ax.scatter(xs, ys, c=colors, s=80, edgecolors="k", zorder=3)
    for (x, y, lab) in zip(xs, ys, labels):
        ax.text(x + 1.0, y + 1.0, lab, fontsize=9)

    # Draw receiver links (virtual rx)
    for n in world.nodes:
        if getattr(n, "rx_id", None) is None:
            continue
        tx = topo.positions[n.id]
        rx = topo.positions[n.rx_id]
        ax.plot([tx[0], rx[0]], [tx[1], rx[1]], color="gray", alpha=0.4, linewidth=1)

    # SNR rings around Wi-Fi transmitters (visual aid)
    if show_snr_rings:
        ring_colors = ["#2ca02c", "#ffbf00", "#ff7f0e", "#d62728"]  # high->low
        ths = list(snr_thresholds_db)
        # add a lower bound ring for clarity
        ths_sorted = sorted(ths, reverse=True)
        for n in world.nodes:
            if not isinstance(n, WifiNode):
                continue
            x, y = topo.positions[n.id]
            for idx, snr_db in enumerate(ths_sorted):
                r = _snr_ring_radius_m(WIFI_TX_POWER_DBM, snr_db)
                circ = plt.Circle((x, y), r, color=ring_colors[min(idx, len(ring_colors)-1)],
                                  fill=False, linewidth=1.5, alpha=0.35, zorder=1)
                ax.add_patch(circ)

        # Legend proxy
        handles = []
        for idx, snr_db in enumerate(ths_sorted):
            h = plt.Line2D([0], [0], color=ring_colors[min(idx, len(ring_colors)-1)], lw=2, alpha=0.6)
            handles.append(h)
        ax.legend(handles, [f"SNR≈{snr_db:.0f} dB" for snr_db in ths_sorted], loc="upper right", title="Wi-Fi rings")

    ax.set_title("Node placement")
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.grid(True)
    ax.axis("equal")

    fig.tight_layout()
    plt.show()
