
"""
Simulation configuration and PHY/MAC parameters.

Design goals:
- Time granularity in Wi-Fi/LAA CCA slots (default 9 us).
- Separate PHY parameters for Wi-Fi and LTE/LAA.
- Realistic-ish 5 GHz path loss reference and noise floor.
"""
from dataclasses import dataclass

# -----------------------------
# Time base
# -----------------------------
CCA_SLOT_US = 9.0                   # Wi-Fi/LAA CCA/backoff slot
SUBFRAME_US = 1000.0                # LTE subframe (1 ms)
CCA_SLOTS_PER_SUBFRAME = int(round(SUBFRAME_US / CCA_SLOT_US))  # 111

# -----------------------------
# Bandwidth / noise
# -----------------------------
BANDWIDTH_HZ = 20e6                 # 20 MHz channel
NOISE_FIGURE_DB = 7.0               # typical UE/NIC
THERMAL_NOISE_DBM_PER_HZ = -174.0   # dBm/Hz
NOISE_FLOOR_DBM = THERMAL_NOISE_DBM_PER_HZ + 10.0 * __import__("math").log10(BANDWIDTH_HZ) + NOISE_FIGURE_DB

# -----------------------------
# Transmit power (approx)
# -----------------------------
WIFI_TX_POWER_DBM = 20.0            # AP/STA EIRP (typical)
LTE_TX_POWER_DBM = 23.0             # small-cell eNB EIRP (typical)

# -----------------------------
# Carrier sense thresholds (approx)
# -----------------------------
# Wi-Fi can detect Wi-Fi preamble at a lower threshold, but for non-802.11 signals it uses ED.
WIFI_PREAMBLE_DETECT_DBM = -82.0    # for 20 MHz 802.11 signals (order-of-magnitude)
WIFI_ED_THRESHOLD_DBM = -62.0       # energy detect threshold (e.g., LTE-U/unknown waveform)
LAA_ED_THRESHOLD_DBM = -72.0        # LAA ED threshold often set lower than Wi-Fi ED (approx)

# -----------------------------
# Path loss model (5 GHz indoor-ish)
# -----------------------------
# Free-space PL at 1m around 5.2GHz is ~46-47 dB.
REFERENCE_DISTANCE_M = 1.0
REFERENCE_LOSS_DB = 46.5
PATHLOSS_EXPONENT = 3.0             # indoor NLoS-ish
SHADOWING_SIGMA_DB = 4.0            # log-normal shadowing (std)

# -----------------------------
# Wi-Fi MAC defaults (simplified EDCA best-effort)
# -----------------------------
WIFI_CW_MIN = 16
WIFI_CW_MAX = 1024
WIFI_RETRY_LIMIT = 7

WIFI_SIFS_US = 16.0
WIFI_DIFS_US = WIFI_SIFS_US + 2.0 * CCA_SLOT_US
WIFI_ACK_US = 40.0                  # ACK airtime (very rough)
WIFI_PREAMBLE_US = 40.0             # preamble+PLCP (rough)

# Payload
WIFI_PAYLOAD_BITS = 12000           # ~1500 bytes

# Wi-Fi MCS table (very simplified): (required SINR dB, spectral efficiency bits/s/Hz)
# Order-of-magnitude thresholds (not standard-exact; tune as needed).
WIFI_MCS_TABLE = [
    (-2.0, 0.5),
    ( 2.0, 1.0),
    ( 5.0, 1.5),
    ( 8.0, 2.0),
    (12.0, 3.0),
    (16.0, 4.0),
    (20.0, 5.0),
    (24.0, 6.0),
]

# -----------------------------
# LTE/LAA PHY defaults (very simplified)
# -----------------------------
LTE_TB_BITS_PER_SUBFRAME = int(3.0 * BANDWIDTH_HZ * (SUBFRAME_US * 1e-6))  # ~3 b/s/Hz spectral eff
LTE_REQ_SINR_DB = 6.0  # rough required SINR for this efficiency

# LAA LBT (Category 4) defaults (Best Effort-ish)
LAA_CW_MIN = 8
LAA_CW_MAX = 256
LAA_DEFER_US = 16.0 + 2.0 * CCA_SLOT_US   # Td ~= 16us + m*9us (rough)
LAA_TXOP_MS = 8.0                         # MCOT/TxOP length for BE (2-10 ms)

# LTE-U CSAT defaults
CSAT_SENSING_WINDOW_MS = 20.0             # 0.5-200 ms typical; choose 20 ms
CSAT_MIN_ON_MS = 4.0
CSAT_MAX_ON_MS = 20.0
CSAT_MIN_OFF_MS = 1.0
CSAT_MAX_OFF_MS = 80.0                    # depends on LDS periodicity; pick 80ms
CSAT_TARGET_WIFI_SHARE = 0.5              # target fraction to leave to Wi-Fi when busy

# -----------------------------
# Topology defaults
# -----------------------------
WIFI_LINK_DISTANCE_M = 10.0
LTE_LINK_DISTANCE_M = 30.0
RX_OFFSET_JITTER_M = 3.0

# RNG seed (set None for non-determinism)
RNG_SEED = 7
