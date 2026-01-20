
import numpy as np
from config import (
    PATHLOSS_EXPONENT, REFERENCE_LOSS_DB, REFERENCE_DISTANCE_M,
    SHADOWING_SIGMA_DB, RNG_SEED
)

class Topology:
    """
    Stores positions for both transmitters and (virtual) receivers.
    Any integer id that appears in positions can be used as tx_id or rx_id.
    """

    def __init__(self, positions: dict[int, tuple[float, float]], *,
                 shadowing_sigma_db: float = SHADOWING_SIGMA_DB,
                 seed: int | None = RNG_SEED):
        self.positions = dict(positions)

        # Cache ids and index mapping for fast matrix operations
        self._ids = np.array(sorted(self.positions.keys()), dtype=int)
        self._id_to_idx = {int(i): k for k, i in enumerate(self._ids)}
        xy = np.array([self.positions[int(i)] for i in self._ids], dtype=float)
        self._xy = xy

        # Distance matrix
        x = xy[:, 0]
        y = xy[:, 1]
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        self._dist = np.hypot(dx, dy)
        self._dist[self._dist < REFERENCE_DISTANCE_M] = REFERENCE_DISTANCE_M

        # Shadowing per directed link (tx->rx). Keep constant over time.
        rng = np.random.default_rng(seed)
        self._shadow = rng.normal(loc=0.0, scale=shadowing_sigma_db, size=self._dist.shape)

        # Precompute pathloss (dB): PL(d)=PL(d0)+10n log10(d/d0) + Xsigma
        self._pl_db = REFERENCE_LOSS_DB + 10.0 * PATHLOSS_EXPONENT * np.log10(self._dist / REFERENCE_DISTANCE_M)
        self._pl_db = self._pl_db + self._shadow

    def distance(self, i: int, j: int) -> float:
        return float(self._dist[self._id_to_idx[i], self._id_to_idx[j]])

    def rx_power_dbm(self, tx_power_dbm: float, tx_id: int, rx_id: int) -> float:
        it = self._id_to_idx[tx_id]
        ir = self._id_to_idx[rx_id]
        return float(tx_power_dbm - self._pl_db[it, ir])
