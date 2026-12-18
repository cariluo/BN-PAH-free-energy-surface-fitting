from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class EnergyData:
    """Energy-coordinate trajectories used for fitting."""

    E_pbe_all: np.ndarray
    E_pbe: np.ndarray
    qS_all: np.ndarray
    qS: np.ndarray
    qT_all: np.ndarray
    qT: np.ndarray
    S0_all: np.ndarray
    S0: np.ndarray
    q0_all: np.ndarray
    q0: np.ndarray
    idx_all: np.ndarray
    idx: np.ndarray
    pbe0_acf: np.ndarray
    stride: int

    @property
    def samples_in_fit(self) -> int:
        return len(self.q0)

    @property
    def q(self) -> np.ndarray:
        return np.column_stack((self.q0, self.qS, self.qT))


def _load_energy_file(data_dir: Path, filename: str, n_samples: int) -> np.ndarray:
    """Load an energy trajectory and ensure it contains enough samples."""
    values = np.atleast_1d(np.loadtxt(data_dir / filename))
    if len(values) < n_samples:
        raise ValueError(
            f"{filename} contains {len(values)} entries, but "
            f"n_samples={n_samples} was requested."
        )
    return values[:n_samples]


def autocorrelation(values: np.ndarray) -> np.ndarray:
    """Compute the normalized, overlap-corrected ACF of a trajectory."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values)):
        raise ValueError(
            "PBE0 energies must contain at least two finite values in one column."
        )
    fluctuations = values - values.mean()
    if not np.any(fluctuations):
        raise ValueError(
            "PBE0 energies are constant; their autocorrelation is undefined."
        )
    n = len(values)
    corr = np.fft.irfft(np.abs(np.fft.rfft(fluctuations, n=2 * n)) ** 2, n=2 * n)[:n]
    corr /= np.arange(n, 0, -1)
    return corr / corr[0]


def load_data(data_dir: Path, n_samples: int) -> EnergyData:
    """Load input energy trajectories and construct fitting coordinates."""
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    E_pbe_all = _load_energy_file(data_dir, "PBE0_energies.txt", n_samples)
    qS_all = _load_energy_file(data_dir, "qS_energies.txt", n_samples)
    qT_all = _load_energy_file(data_dir, "qT_energies.txt", n_samples)
    S0_all = _load_energy_file(data_dir, "S0_energies.txt", n_samples)

    pbe0_acf = autocorrelation(E_pbe_all)
    crossings = np.flatnonzero(pbe0_acf[1:] <= 0)
    if not len(crossings):
        raise ValueError(
            "PBE0 autocorrelation does not reach zero; cannot determine a stride."
        )
    stride = int(crossings[0] + 1)
    E_pbe = E_pbe_all[::stride]
    qS = qS_all[::stride]
    qT = qT_all[::stride]
    S0 = S0_all[::stride]

    q0_all = S0_all - E_pbe_all
    q0 = S0 - E_pbe

    idx_all = np.arange(len(E_pbe_all))
    idx = idx_all[::stride]

    return EnergyData(
        E_pbe_all=E_pbe_all,
        E_pbe=E_pbe,
        qS_all=qS_all,
        qS=qS,
        qT_all=qT_all,
        qT=qT,
        S0_all=S0_all,
        S0=S0,
        q0_all=q0_all,
        q0=q0,
        idx_all=idx_all,
        idx=idx,
        pbe0_acf=pbe0_acf,
        stride=stride,
    )
