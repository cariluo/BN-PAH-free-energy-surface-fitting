from dataclasses import dataclass
from pathlib import Path
from typing import Literal

THEORY_LABELS = {
    "eom-ccsdft": "EOM-CCSD(fT)/def2-svp",
    "eom-ccsdft-def2-tzvp": "EOM-CCSD(fT)/def2-tzvp",
    "CC2": "CC2/def2-tzvp",
    "ADC2": "ADC2/def2-tzvp",
    "PBE0": "PBE0/def2-tzvp",
    "SCAN": "SCAN/def2-tzvp",
    "revM11": "revM11/def2-tzvp",
}

# Paths are relative to the repository root, like the results directory.
THEORY_DATA_DIRS = {
    "eom-ccsdft": Path("data/eom-ccsdft/def2-svp"),
    "eom-ccsdft-def2-tzvp": Path("data/eom-ccsdft/def2-tzvp"),
    "CC2": Path("data/CC2"),
    "ADC2": Path("data/ADC2"),
    "PBE0": Path("data/TDDFT/PBE0"),
    "SCAN": Path("data/TDDFT/SCAN"),
    "revM11": Path("data/TDDFT/revM11"),
}


@dataclass(frozen=True)
class Parameters:
    """Parameters controlling the free-energy surface calculation."""

    temperature: float = 300.0
    kB: float = 3.166811563e-6  # Hartree / K
    n_samples: int = 30000
    time_step_fs: float = 0.48378
    fit_padding_factor: float = 1.0
    projection_padding_factor: float = 2.0
    q0_padding_factor: float = 1.0
    n_grid: int | None = None  # None selects the integration grid automatically
    model: Literal[
        "squared_cubic",
        "squared_quadratic",
        "squared_quadratic_plus_cubic",
        "cubic",
        "harmonic",
    ] = "squared_cubic"
    initialization: Literal["default", "squared_quadratic_fit"] = "default"

    @property
    def n_grid_surface(self) -> int:
        """Number of points per surface axis, derived from projection padding."""
        return round(150 * (1 + 2 * self.projection_padding_factor))

    @property
    def n_q0(self) -> int:
        """Number of q0 integration points, derived from q0 padding."""
        return round(150 * (1 + 2 * self.q0_padding_factor))

    @property
    def plot_padding_factor(self) -> float:
        """Backward-compatible alias for projection_padding_factor."""
        return self.projection_padding_factor

    @property
    def kBT(self) -> float:
        return self.kB * self.temperature

    @property
    def beta(self) -> float:
        return 1.0 / self.kBT
