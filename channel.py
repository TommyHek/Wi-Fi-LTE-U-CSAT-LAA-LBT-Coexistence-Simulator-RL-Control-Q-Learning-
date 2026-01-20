
import math
from dataclasses import dataclass

from topology import Topology
from config import (
    NOISE_FLOOR_DBM,
    WIFI_PREAMBLE_DETECT_DBM,
    WIFI_ED_THRESHOLD_DBM,
    LAA_ED_THRESHOLD_DBM,
)


def dbm_to_mw(p_dbm: float) -> float:
    return 10.0 ** (p_dbm / 10.0)


def mw_to_dbm(p_mw: float) -> float:
    if p_mw <= 0.0:
        return -999.0
    return 10.0 * math.log10(p_mw)


@dataclass
class Transmission:
    tx_node: object           # reference to node
    tx_id: int
    rx_id: int
    tx_power_dbm: float
    remaining_slots: int
    phy: str                  # 'wifi' or 'lte'
    payload_bits: int
    req_sinr_db: float

    # runtime
    min_sinr_db: float = 999.0
    success: bool | None = None


class Channel:
    """
    Slot-based channel with:
    - energy-based carrier sensing (with Wi-Fi preamble-detection shortcut for Wi-Fi signals)
    - per-slot SINR tracking (min SINR over packet) for decode success

    v4 additions:
    - busy-ratio counters split by RAT/flavor for RL observability:
      * busy_slots_wifi
      * busy_slots_lte
      * busy_slots_lte_csat
      * busy_slots_lte_lbt
    """
    def __init__(self, ch_idx: int, topo: Topology):
        self.ch_idx = ch_idx
        self.topology = topo
        self.active_txs: list[Transmission] = []

        # aggregate stats (cumulative)
        self.busy_slots = 0
        self.total_slots = 0

        # split stats (cumulative)
        self.busy_slots_wifi = 0
        self.busy_slots_lte = 0
        self.busy_slots_lte_csat = 0
        self.busy_slots_lte_lbt = 0

    def energy_mw_at(self, node_id: int) -> float:
        e = 0.0
        for tx in self.active_txs:
            pr_dbm = self.topology.rx_power_dbm(tx.tx_power_dbm, tx.tx_id, node_id)
            e += dbm_to_mw(pr_dbm)
        return e

    def is_busy_for(self, node) -> bool:
        """
        node: has attributes .id and .phy ('wifi' or 'lte')
        """
        if not self.active_txs:
            return False

        node_id = node.id
        node_phy = getattr(node, "phy", "wifi")

        # 1) Wi-Fi preamble detect: if sensing node is Wi-Fi and the signal is Wi-Fi.
        if node_phy == "wifi":
            for tx in self.active_txs:
                if tx.phy != "wifi":
                    continue
                pr_dbm = self.topology.rx_power_dbm(tx.tx_power_dbm, tx.tx_id, node_id)
                if pr_dbm >= WIFI_PREAMBLE_DETECT_DBM:
                    return True

        # 2) Energy detection on aggregate energy
        e_dbm = mw_to_dbm(self.energy_mw_at(node_id))

        if node_phy == "wifi":
            return e_dbm >= WIFI_ED_THRESHOLD_DBM
        else:
            # LAA/LTE energy detect
            return e_dbm >= LAA_ED_THRESHOLD_DBM

    def step_slot(self):
        """
        Advance the channel by one CCA slot:
        - update SINR for all active transmissions in this slot
        - decrement remaining_slots
        - return finished transmission results [(tx, success_bool), ...]
        """
        self.total_slots += 1

        if self.active_txs:
            self.busy_slots += 1

            # Split busy counters
            has_wifi = any(tx.phy == "wifi" for tx in self.active_txs)
            has_lte = any(tx.phy == "lte" for tx in self.active_txs)
            if has_wifi:
                self.busy_slots_wifi += 1
            if has_lte:
                self.busy_slots_lte += 1

            # LTE flavor split (optional)
            for tx in self.active_txs:
                if tx.phy != "lte":
                    continue
                flavor = getattr(tx.tx_node, "lte_flavor", None)
                if flavor == "CSAT":
                    self.busy_slots_lte_csat += 1
                    break
            for tx in self.active_txs:
                if tx.phy != "lte":
                    continue
                flavor = getattr(tx.tx_node, "lte_flavor", None)
                if flavor == "LBT":
                    self.busy_slots_lte_lbt += 1
                    break

        # Update per-slot SINR tracking
        if self.active_txs:
            noise_mw = dbm_to_mw(NOISE_FLOOR_DBM)
            # For each active tx, compute SINR at its receiver, given all other txs
            for i, tx in enumerate(self.active_txs):
                pr_sig_dbm = self.topology.rx_power_dbm(tx.tx_power_dbm, tx.tx_id, tx.rx_id)
                sig_mw = dbm_to_mw(pr_sig_dbm)

                interf_mw = 0.0
                for j, oth in enumerate(self.active_txs):
                    if i == j:
                        continue
                    pr_i_dbm = self.topology.rx_power_dbm(oth.tx_power_dbm, oth.tx_id, tx.rx_id)
                    interf_mw += dbm_to_mw(pr_i_dbm)

                sinr_db = -999.0
                if sig_mw > 0.0:
                    sinr_db = 10.0 * math.log10(sig_mw / (interf_mw + noise_mw))

                if sinr_db < tx.min_sinr_db:
                    tx.min_sinr_db = sinr_db

        # Decrement and collect finished
        finished: list[Transmission] = []
        still: list[Transmission] = []
        for tx in self.active_txs:
            tx.remaining_slots -= 1
            if tx.remaining_slots <= 0:
                finished.append(tx)
            else:
                still.append(tx)
        self.active_txs = still

        results = []
        for tx in finished:
            success = (tx.min_sinr_db >= tx.req_sinr_db)
            tx.success = success
            results.append((tx, success))
        return results

    def busy_ratio(self) -> float:
        if self.total_slots <= 0:
            return 0.0
        return self.busy_slots / self.total_slots
