
import math
import random
from collections import deque

from config import (
    CCA_SLOT_US, SUBFRAME_US, CCA_SLOTS_PER_SUBFRAME, BANDWIDTH_HZ,
    WIFI_TX_POWER_DBM, LTE_TX_POWER_DBM,
    WIFI_CW_MIN, WIFI_CW_MAX, WIFI_RETRY_LIMIT,
    WIFI_DIFS_US, WIFI_SIFS_US, WIFI_ACK_US, WIFI_PREAMBLE_US,
    WIFI_PAYLOAD_BITS, WIFI_MCS_TABLE,
    LTE_TB_BITS_PER_SUBFRAME, LTE_REQ_SINR_DB,
    LAA_CW_MIN, LAA_CW_MAX, LAA_DEFER_US, LAA_TXOP_MS,
    CSAT_SENSING_WINDOW_MS, CSAT_MIN_ON_MS, CSAT_MAX_ON_MS,
    CSAT_MIN_OFF_MS, CSAT_MAX_OFF_MS, CSAT_TARGET_WIFI_SHARE,
    WIFI_ED_THRESHOLD_DBM,
    RNG_SEED,
)

from channel import mw_to_dbm

random.seed(RNG_SEED)


def us_to_slots(us: float) -> int:
    return int(math.ceil(us / CCA_SLOT_US))


def ms_to_slots(ms: float) -> int:
    return us_to_slots(ms * 1000.0)


def pick_mcs_from_snr(snr_db: float) -> tuple[float, float]:
    """
    Returns (req_sinr_db, spectral_efficiency_bpshz)
    Choose highest MCS whose threshold <= snr_db.
    """
    chosen = WIFI_MCS_TABLE[0]
    for th, se in WIFI_MCS_TABLE:
        if snr_db >= th:
            chosen = (th, se)
        else:
            break
    return chosen


class BaseNode:
    def __init__(self, node_id: int, channel_idx: int, topo, tx_power_dbm: float, phy: str):
        self.id = node_id
        self.channel_idx = channel_idx
        self.topology = topo
        self.tx_power_dbm = tx_power_dbm
        self.phy = phy  # 'wifi' or 'lte'

        # For LTE nodes, annotate the coexistence flavor for metrics/UI
        self.lte_flavor: str | None = None  # 'CSAT' or 'LBT'

        # Link endpoint (virtual receiver id in Topology.positions)
        self.rx_id: int | None = None

        # Cumulative counters
        self.success_bits = 0
        self.generated_bits = 0
        self.failed_pkts = 0  # decode failures (attempt-level)

        # Attempt-level counters (for fail/retry stats)
        self.tx_attempts = 0
        self.tx_success = 0
        self.tx_fail = 0

        # Wi-Fi-specific extras (may remain 0 for LTE)
        self.retry_events = 0
        self.dropped_pkts = 0

        # Simple label for plots
        self.label = f"{self.phy.upper()} {self.id}"

        # Single in-flight transmission guard
        self._in_flight = False

    def notify_tx_result(self, success: bool, bits: int):
        if success:
            self.success_bits += bits
        else:
            self.failed_pkts += 1

    def on_tx_result(self, tx, success: bool):
        """Default handler. Nodes can override."""
        self.notify_tx_result(success, tx.payload_bits)
        if success:
            self.tx_success += 1
        else:
            self.tx_fail += 1
        self._in_flight = False

    def hol_delay_s(self, now_slot: int) -> float:
        return 0.0


class WifiNode(BaseNode):
    """
    Wi-Fi DCF/EDCA BE-like model:
    - DIFS + backoff in CCA slots
    - exponential backoff on failure
    - fixed payload; duration depends on chosen MCS

    v4 additions:
    - queue items carry enqueue timestamp (slot) to expose HOL delay proxy
    - attempt/success/fail/retry/drop counters for more realistic DCF observability
    """
    def __init__(
        self,
        node_id: int,
        channel_idx: int,
        topo,
        cw_min: int = WIFI_CW_MIN,
        cw_max: int = WIFI_CW_MAX,
        retry_limit: int = WIFI_RETRY_LIMIT,
        lambda_pkts_per_s: float = 200.0,
        saturated: bool = True,
    ):
        super().__init__(node_id, channel_idx, topo, WIFI_TX_POWER_DBM, phy="wifi")
        self.cw_min = cw_min
        self.cw_max = cw_max
        self.cw = cw_min
        self.retry_limit = retry_limit

        self.lambda_pkts_per_s = lambda_pkts_per_s
        self.saturated = saturated

        # queue items: (payload_bits, enqueue_slot)
        self.queue: deque[tuple[int, int]] = deque()
        self.queue_bits: int = 0

        self.retry_cnt = 0

        # State machine
        self.state = "IDLE"     # IDLE / DIFS / BACKOFF
        self.difs_cnt = 0
        self.backoff_cnt = 0

        self.label = f"Wi-Fi {self.id}"

    def hol_delay_s(self, now_slot: int) -> float:
        if not self.queue:
            return 0.0
        _, enq_slot = self.queue[0]
        return max(0.0, (now_slot - enq_slot) * CCA_SLOT_US * 1e-6)

    def _enqueue(self, bits: int, now_slot: int):
        self.queue.append((bits, now_slot))
        self.queue_bits += bits
        self.generated_bits += bits

    def _arrival_process(self, now_slot: int):
        if self.saturated:
            # keep at least one packet queued
            if len(self.queue) == 0:
                self._enqueue(WIFI_PAYLOAD_BITS, now_slot)
            return

        # Poisson arrivals (per CCA slot)
        slot_s = CCA_SLOT_US * 1e-6
        p = min(self.lambda_pkts_per_s * slot_s, 1.0)
        if random.random() < p:
            self._enqueue(WIFI_PAYLOAD_BITS, now_slot)

    def _start_difs(self):
        self.difs_cnt = us_to_slots(WIFI_DIFS_US)
        self.state = "DIFS"

    def _start_backoff(self):
        self.backoff_cnt = random.randint(0, self.cw - 1) if self.cw > 1 else 0
        self.state = "BACKOFF"

    def step(self, world):
        ch = world.channels[self.channel_idx]

        self._arrival_process(world.time_slots)

        if self._in_flight:
            return None

        if self.state == "IDLE":
            if len(self.queue) > 0:
                self._start_difs()
            return None

        if self.state == "DIFS":
            if ch.is_busy_for(self):
                # DIFS must be continuous idle
                self.difs_cnt = us_to_slots(WIFI_DIFS_US)
                return None
            self.difs_cnt -= 1
            if self.difs_cnt <= 0:
                self._start_backoff()
            return None

        if self.state == "BACKOFF":
            if ch.is_busy_for(self):
                return None  # freeze
            if self.backoff_cnt > 0:
                self.backoff_cnt -= 1
                return None

            if len(self.queue) == 0:
                self.state = "IDLE"
                return None

            # Transmit one data frame + SIFS + ACK (channel occupancy)
            payload_bits, _enq_slot = self.queue.popleft()
            self.queue_bits -= payload_bits

            # Choose MCS based on SNR (signal/noise only)
            if self.rx_id is None:
                raise RuntimeError("WifiNode.rx_id not set")
            pr_dbm = self.topology.rx_power_dbm(self.tx_power_dbm, self.id, self.rx_id)
            snr_db = pr_dbm - world.noise_floor_dbm
            req_sinr_db, se = pick_mcs_from_snr(snr_db)

            t_data_s = payload_bits / (se * BANDWIDTH_HZ)
            duration_us = WIFI_PREAMBLE_US + (t_data_s * 1e6) + WIFI_SIFS_US + WIFI_ACK_US
            duration_slots = us_to_slots(duration_us)

            self._in_flight = True
            self.tx_attempts += 1

            return {
                "tx_node": self,
                "tx_power_dbm": self.tx_power_dbm,
                "rx_id": self.rx_id,
                "duration_slots": duration_slots,
                "phy": "wifi",
                "payload_bits": payload_bits,
                "req_sinr_db": req_sinr_db,
            }

        return None

    def on_tx_result(self, tx, success: bool):
        self.notify_tx_result(success, tx.payload_bits)

        if success:
            self.tx_success += 1
            self.cw = self.cw_min
            self.retry_cnt = 0
            self.state = "IDLE"
        else:
            self.tx_fail += 1
            self.retry_cnt += 1
            if self.retry_cnt > self.retry_limit:
                # drop the frame
                self.dropped_pkts += 1
                self.retry_cnt = 0
                self.cw = self.cw_min
                self.state = "IDLE"
            else:
                # retry
                self.retry_events += 1
                self.cw = min(self.cw * 2, self.cw_max)
                # must do DIFS again then backoff
                self._start_difs()

        self._in_flight = False


class LteCsatNode(BaseNode):
    """
    LTE-U (no LBT): adaptive duty-cycle (CSAT) based on energy sensing.

    v4 additions:
    - RL may override duty-cycle and/or channel selection:
        set_rl(duty=..., channel=...)
      When overridden, CSAT sensing is still performed to produce observations,
      but the duty mapping is not used.
    """
    def __init__(self, node_id: int, channel_idx: int, topo, scan_interval_ms: float = 200.0):
        super().__init__(node_id, channel_idx, topo, LTE_TX_POWER_DBM, phy="lte")
        self.lte_flavor = "CSAT"
        self.label = f"LTE-U (CSAT) {self.id}"

        self.scan_interval_slots = ms_to_slots(scan_interval_ms)
        self._scan_t = 0
        self._scan_baseline = {}  # ch_idx -> (busy_slots, total_slots)

        # CSAT sensing
        self.sense_window_slots = ms_to_slots(CSAT_SENSING_WINDOW_MS)
        self._sense_cnt = 0
        self._sense_busy = 0
        self.last_sense_busy_ratio = 0.0

        # duty-cycle schedule (on/off)
        self.on_slots = ms_to_slots(10.0)
        self.off_slots = ms_to_slots(10.0)
        self._phase = "ON"  # ON / OFF
        self._phase_cnt = 0

        # Subframe pacing
        self._subframe_gap = 0  # count down to next subframe start

        # RL overrides
        self._rl_duty_override: float | None = None
        self._rl_channel_override: int | None = None

    def set_rl(self, duty: float | None = None, channel: int | None = None):
        if duty is not None:
            self._rl_duty_override = float(duty)
        if channel is not None:
            self._rl_channel_override = int(channel)
            self.channel_idx = int(channel)

    def clear_rl(self):
        self._rl_duty_override = None
        self._rl_channel_override = None

    def _maybe_carrier_select(self, world):
        # If RL is controlling the channel, do not run built-in carrier selection
        if self._rl_channel_override is not None:
            return

        self._scan_t += 1
        if self._scan_t < self.scan_interval_slots:
            return

        self._scan_t = 0
        # Snapshot deltas per channel since last scan
        best_ch = self.channel_idx
        best_ratio = 1.0

        for idx, ch in enumerate(world.channels):
            prev = self._scan_baseline.get(idx, (0, 0))
            dbusy = ch.busy_slots - prev[0]
            dtotal = ch.total_slots - prev[1]
            ratio = (dbusy / dtotal) if dtotal > 0 else 0.0
            if ratio < best_ratio:
                best_ratio = ratio
                best_ch = idx
            self._scan_baseline[idx] = (ch.busy_slots, ch.total_slots)

        self.channel_idx = best_ch

    def _update_csat(self, world):
        # Energy sensing at eNB location with ED threshold -62 dBm (per lecture)
        ch = world.channels[self.channel_idx]
        e_dbm = mw_to_dbm(ch.energy_mw_at(self.id))
        if e_dbm >= WIFI_ED_THRESHOLD_DBM:
            self._sense_busy += 1
        self._sense_cnt += 1

        if self._sense_cnt < self.sense_window_slots:
            return

        busy_ratio = self._sense_busy / max(1, self._sense_cnt)
        self.last_sense_busy_ratio = float(busy_ratio)

        # Map busy_ratio -> LTE duty cycle (default CSAT) or RL override
        if self._rl_duty_override is None:
            duty = 1.0 - busy_ratio * CSAT_TARGET_WIFI_SHARE
            duty = max(0.1, min(0.9, duty))
        else:
            duty = max(0.05, min(0.95, float(self._rl_duty_override)))

        # Choose a period and compute on/off within constraints
        period_ms = 40.0
        on_ms = max(CSAT_MIN_ON_MS, min(CSAT_MAX_ON_MS, duty * period_ms))
        off_ms = max(CSAT_MIN_OFF_MS, min(CSAT_MAX_OFF_MS, period_ms - on_ms))

        self.on_slots = ms_to_slots(on_ms)
        self.off_slots = ms_to_slots(off_ms)

        # reset sensing counters
        self._sense_cnt = 0
        self._sense_busy = 0

    def step(self, world):
        self._maybe_carrier_select(world)
        self._update_csat(world)

        # update ON/OFF phase
        self._phase_cnt += 1
        if self._phase == "ON" and self._phase_cnt >= self.on_slots:
            self._phase = "OFF"
            self._phase_cnt = 0
        elif self._phase == "OFF" and self._phase_cnt >= self.off_slots:
            self._phase = "ON"
            self._phase_cnt = 0

        if self._phase != "ON":
            return None

        if self._in_flight:
            return None

        # Pace at LTE subframe rate
        if self._subframe_gap > 0:
            self._subframe_gap -= 1
            return None

        if self.rx_id is None:
            raise RuntimeError("LteCsatNode.rx_id not set")

        self.generated_bits += LTE_TB_BITS_PER_SUBFRAME
        self.tx_attempts += 1
        self._in_flight = True
        self._subframe_gap = CCA_SLOTS_PER_SUBFRAME - 1  # occupy exactly one subframe

        return {
            "tx_node": self,
            "tx_power_dbm": self.tx_power_dbm,
            "rx_id": self.rx_id,
            "duration_slots": CCA_SLOTS_PER_SUBFRAME,
            "phy": "lte",
            "payload_bits": LTE_TB_BITS_PER_SUBFRAME,
            "req_sinr_db": LTE_REQ_SINR_DB,
        }

    def on_tx_result(self, tx, success: bool):
        self.notify_tx_result(success, tx.payload_bits)
        if success:
            self.tx_success += 1
        else:
            self.tx_fail += 1
        self._in_flight = False


class LteLbtNode(BaseNode):
    """
    LAA (with LBT):
    - Category 4 LBT-like: defer (continuous idle) then random backoff in CCA slots
    - After winning, transmit a TxOP consisting of multiple LTE subframes.
    - Variable contention window (VCW) based on TxOP outcome.
    """
    def __init__(
        self,
        node_id: int,
        channel_idx: int,
        topo,
        cw_min: int = LAA_CW_MIN,
        cw_max: int = LAA_CW_MAX,
        defer_us: float = LAA_DEFER_US,
        txop_ms: float = LAA_TXOP_MS,
    ):
        super().__init__(node_id, channel_idx, topo, LTE_TX_POWER_DBM, phy="lte")
        self.lte_flavor = "LBT"
        self.label = f"LAA (LBT) {self.id}"

        self.cw_min = cw_min
        self.cw_max = cw_max
        self.cw = cw_min

        self.defer_slots = us_to_slots(defer_us)
        self.txop_subframes = max(1, int(round(txop_ms)))  # 1ms subframes

        self.state = "DEFER"  # DEFER / BACKOFF / TXOP
        self.defer_cnt = self.defer_slots
        self.backoff_cnt = 0

        self.txop_remaining = 0
        self.txop_failed = False

        # pacing subframes during TXOP
        self._subframe_gap = 0

        # optional RL override for channel
        self._rl_channel_override: int | None = None

    def set_rl(self, channel: int | None = None):
        if channel is not None:
            self._rl_channel_override = int(channel)
            self.channel_idx = int(channel)

    def clear_rl(self):
        self._rl_channel_override = None

    def _start_backoff(self):
        self.backoff_cnt = random.randint(0, self.cw - 1) if self.cw > 1 else 0
        self.state = "BACKOFF"

    def _start_txop(self):
        self.state = "TXOP"
        self.txop_remaining = self.txop_subframes
        self.txop_failed = False
        self._subframe_gap = 0

    def step(self, world):
        ch = world.channels[self.channel_idx]

        if self.state == "DEFER":
            if ch.is_busy_for(self):
                self.defer_cnt = self.defer_slots
                return None
            self.defer_cnt -= 1
            if self.defer_cnt <= 0:
                self._start_backoff()
            return None

        if self.state == "BACKOFF":
            if ch.is_busy_for(self):
                return None  # freeze
            if self.backoff_cnt > 0:
                self.backoff_cnt -= 1
                return None
            # win channel
            self._start_txop()
            return None

        if self.state == "TXOP":
            if self.txop_remaining <= 0:
                # TxOP complete: update CW
                if self.txop_failed:
                    self.cw = min(self.cw * 2, self.cw_max)
                else:
                    self.cw = self.cw_min
                self.state = "DEFER"
                self.defer_cnt = self.defer_slots
                return None

            if self._in_flight:
                return None

            if self._subframe_gap > 0:
                self._subframe_gap -= 1
                return None

            if self.rx_id is None:
                raise RuntimeError("LteLbtNode.rx_id not set")

            # send one LTE subframe
            self.generated_bits += LTE_TB_BITS_PER_SUBFRAME
            self.tx_attempts += 1
            self._in_flight = True
            self._subframe_gap = CCA_SLOTS_PER_SUBFRAME - 1
            self.txop_remaining -= 1

            return {
                "tx_node": self,
                "tx_power_dbm": self.tx_power_dbm,
                "rx_id": self.rx_id,
                "duration_slots": CCA_SLOTS_PER_SUBFRAME,
                "phy": "lte",
                "payload_bits": LTE_TB_BITS_PER_SUBFRAME,
                "req_sinr_db": LTE_REQ_SINR_DB,
            }

        return None

    def on_tx_result(self, tx, success: bool):
        self.notify_tx_result(success, tx.payload_bits)
        if success:
            self.tx_success += 1
        else:
            self.tx_fail += 1
            self.txop_failed = True
        self._in_flight = False
