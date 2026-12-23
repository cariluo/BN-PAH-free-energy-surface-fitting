# BN-PAH Free-Energy Surface Fitting

Analysis and fitting tools for constructing free-energy surfaces in the `(q_S, q_T)` coordinate space for BN-PAH excited-state simulations.

## Installation

### Clone the repository

```bash
git clone https://github.com/cariluo/BN-PAH-free-energy-surface-fitting.git
cd BN-PAH-free-energy-surface-fitting
```

### Install the project

```bash
python -m pip install -e .
```

The project dependencies (NumPy, SciPy, and Matplotlib) are specified in `pyproject.toml` and will be installed automatically.

### Verify the installation

```bash
python -c "import numpy, scipy, matplotlib; print('Installation successful')"
```

## Input data

The analysis uses four one-column trajectories for each selected level of theory. Put them in the selected theory directory. TDDFT functionals are nested under `data/TDDFT/`; the other levels are directly under `data/`:

```text
BN-PAH-free-energy-surface-fitting/
├── data/
│   ├── eom-ccsdft/
│   │   ├── def2-svp/
│   │   └── def2-tzvp/
│   ├── CC2/
│   ├── ADC2/
│   └── TDDFT/
│       ├── PBE0/
│       │   ├── PBE0_energies.txt
│       │   ├── qS_energies.txt
│       │   ├── qT_energies.txt
│       │   └── S0_energies.txt
│       ├── revM11/
│       └── SCAN/
```

| File | Quantity used by the workflow | Units |
| --- | --- | --- |
| `PBE0_energies.txt` | PBE0 reference-energy trajectory. It defines the autocorrelation-based sampling stride and is used with `S0_energies.txt` to construct \(q_0 = S_0 - E_\mathrm{PBE0}\). The filename remains `PBE0_energies.txt` for every theory directory because this reference trajectory is used throughout the workflow. | Hartree |
| `S0_energies.txt` | Ground-state energy trajectory, \(S_0\). | Hartree |
| `qS_energies.txt` | Singlet energy coordinate, \(q_S\). | Hartree |
| `qT_energies.txt` | Triplet energy coordinate, \(q_T\). | Hartree |

Each file must contain one finite value per trajectory step. The four trajectories must have matching lengths and be time-aligned. The code reads the first `n_samples` values (30,000 by default).

The large trajectory files are intentionally not included in the GitHub repository. The directory layout above describes where to place them after cloning.

## Running

Install the package, then run the analysis from a directory whose relative `data/` layout matches the one above—normally the repository root:

```bash
python -m pip install -e .
bn-pah-fes
```

Before running, verify that the selected theory directory contains the four required files. For example:

```bash
ls data/CC2/
```

The command first prompts for a level of theory: `eom-ccsdft` (def2-svp), `CC2`, `ADC2`, `PBE0`, `SCAN`, `revM11`, or `eom-ccsdft-def2-tzvp`. Press Enter to select the def2-svp EOM-CCSD(fT) data. It then prompts for one or more free-energy models; enter their numbers separated by commas. Every selected model uses the same chosen theory directory.

For PBE0, revM11, and SCAN, input files are read from `data/TDDFT/<theory>/`. The EOM-CCSD(fT) choices read from `data/eom-ccsdft/def2-svp/` and `data/eom-ccsdft/def2-tzvp/`; CC2 and ADC2 are read from `data/<theory>/`. Results are written to `results/<theory>/`, with model-specific files in `results/<theory>/<model>/`. Directory names are case-sensitive.

The PBE0 reference-energy autocorrelation plot is saved as `results/<theory>/energy_autocorrelation.png`. Other shared diagnostics are written to the same directory; model-specific results are written to the model subdirectory.

## Workflow

`bn-pah-fes` performs the following steps:

1. Reads the PBE0 reference-energy, \(S_0\), \(q_S\), and \(q_T\) trajectories.
2. Computes the normalized autocorrelation of the PBE0 reference-energy trajectory using the first `n_samples` values, then chooses the first positive lag at which it is zero or negative as the sampling stride. The command reports this lag in steps and femtoseconds and saves an ACF plot.
3. Constructs `q0 = S0 - PBE0` and subsamples all trajectories at indices 0, stride, 2 × stride, and so on.
4. Builds a reweighted two-dimensional KDE estimate of the empirical free-energy surface in \(q_S,q_T\).
5. Fits a selected polynomial representation of the 3D free energy in `(q0, qS, qT)` using an L-BFGS-B likelihood optimization.
6. Numerically integrates over `q0` to obtain `ΔG0(qS,qT)`.
7. Constructs the singlet and triplet surfaces using `ΔGS = ΔG0 + qS` and `ΔGT = ΔG0 + qT`.
8. Writes diagnostic data and 2D/3D surface plots to `results/`.

The PBE0 reference-energy ACF subtracts the mean, uses an FFT with zero padding, corrects for the number of overlapping pairs, and is normalized to 1 at zero lag. The stride is determined from this reference-energy trajectory rather than set manually. Its first zero-crossing is a practical sampling choice, not proof that samples are statistically independent—especially for \(q_S\), \(q_T\), or \(q_0\).

The fit automatically chooses the number of points per axis in its 3D normalization grid. It standardizes the sampled coordinates, finds the smallest standard deviation along any correlated direction, and chooses a grid whose largest axis spacing is at most 2.5 times that width, with at least 50 points per axis. The selected size is printed and included in the output filename. This is a heuristic, not a guarantee of a converged fit: check sensitive results by repeating the fit with a finer grid and comparing the fitted surfaces. Automatic selection stops if the estimate exceeds 150 points per axis or the coordinates are degenerate; memory and runtime grow roughly with the cube of the grid size. To choose a grid manually, set `n_grid` in `Parameters` in `src/bn_pah_fes/config.py` to an integer, for example `100`; the default `None` enables automatic selection. The surface plotting grids are configured separately.

The time axis assumes consecutive input values are separated by `time_step_fs = 0.48378` fs, set in `Parameters` in `src/bn_pah_fes/config.py`. Change it if your saved trajectory has a different spacing. This setting affects the reported time and plot, not the stride in steps. Constant, nonfinite, or too-short PBE0 trajectories cannot define this ACF; if no zero-crossing is found, the analysis stops with an error rather than choosing an arbitrary stride.

## Notes

The model is selected interactively when running `fit_free_energy.py`:

- `"squared_cubic"`: \(\Delta G_\mathrm{PBE} = P_3(q_0,q_S,q_T)^2\), using a 20-term cubic polynomial.
- `"cubic"`: \(\Delta G_\mathrm{PBE} = P_3(q_0,q_S,q_T)\), using the same 20-term cubic polynomial without squaring it.
- `"harmonic"`: an unsquared quadratic polynomial.

The fitted 3D surface is subsequently reweighted by `exp(-beta*q0)` and integrated numerically over `q0` to construct the 2D surfaces.

This repository contains the analysis code; large trajectory/energy datasets are intentionally not included.


### Squared-quadratic plus cubic model

`"squared_quadratic"` fits \(\Delta G_\mathrm{PBE}=P_2(q_0,q_S,q_T)^2\) with the 10-term quadratic basis.

`"squared_quadratic_plus_cubic"` fits
\(\Delta G_\mathrm{PBE}=P_2(q_0,q_S,q_T)^2+A_3(q_0,q_S,q_T)\), where
\(A_3\) contains only the ten pure cubic monomials. This is distinct from
`"squared_cubic"`, which squares the entire cubic polynomial.

To first fit the squared-quadratic baseline and then add the cubic correction,
use:

```python
Parameters(
    model="squared_quadratic_plus_cubic",
    initialization="squared_quadratic_fit",
)
```

