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

## Data

A `data/` directory is already included in the repository. Place the four input energy files in the directory for the selected level of theory. TDDFT functionals are nested under `data/TDDFT/`; the other levels have directories directly under `data/`:

```text
BN-PAH-free-energy-surface-fitting/
├── fit_free_energy.py
├── pyproject.toml
├── README.md
└── data/
    ├── eom-ccsdft/
    ├── CC2/
    ├── ADC2/
    └── TDDFT/
        ├── PBE0/
        │   ├── PBE0_energies.txt
        │   ├── qS_energies.txt
        │   ├── qT_energies.txt
        │   └── S0_energies.txt
        ├── revM11/
        └── SCAN/
```

Each theory directory should contain the four files shown for PBE0 above. Each file should contain one energy value per trajectory step, with matching lengths.

The large data files are intentionally not included in the GitHub repository. The `data/` directory is provided so the files can be placed there immediately after cloning the repository.

## Running

After cloning the repository and installing the dependencies, make sure the terminal is currently inside the `BN-PAH-free-energy-surface-fitting` directory. You can check your location with:

```bash
pwd
```

The directory should end with:

```text
BN-PAH-free-energy-surface-fitting
```

If you are not already there, change into the repository directory with:

```bash
cd /path/to/BN-PAH-free-energy-surface-fitting
```

Before running the analysis, confirm that the four input files are in the selected folder (here, `data/CC2`):

```bash
ls data/CC2/
```

You should see:

```text
PBE0_energies.txt
qS_energies.txt
qT_energies.txt
S0_energies.txt
```

Then run the analysis from the repository directory with:

```bash
python fit_free_energy.py
```

First choose one level of theory from the numbered menu: `eom-ccsdft`, `CC2`, `ADC2`, `PBE0`, `SCAN`, or `revM11`. Press Enter to select `eom-ccsdft`. Then select one or more models by entering their numbers separated by commas. Every selected model uses the chosen theory's data.

For PBE0, revM11, and SCAN, the script reads input files from `data/TDDFT/<theory>/`. For eom-ccsdft, CC2, and ADC2, it reads from `data/<theory>/`. It creates `results/<theory>/` for the output. Folder names are case-sensitive. Model-specific results are placed in subfolders named for each model.

The PBE0 autocorrelation plot is saved as `results/<theory>/energy_autocorrelation.png`. Other shared plots are saved in the same folder, and model-specific results in `results/<theory>/<model>/`.

## Workflow

`fit_free_energy.py` performs the following steps:

1. Reads PBE0, S0, S1, and T1-related energy-coordinate trajectories.
2. Computes the normalized PBE0 energy autocorrelation using the first `n_samples` values and chooses the first positive lag where it is zero or negative as the stride. The script prints that lag in steps and femtoseconds and saves an ACF plot.
3. Constructs `q0 = S0 - PBE0` and subsamples all trajectories at indices 0, stride, 2 × stride, and so on.
4. Builds a reweighted 2D KDE estimate of the empirical free-energy surface.
5. Fits a selected polynomial representation of the 3D free energy in `(q0, qS, qT)` using an L-BFGS-B likelihood optimization.
6. Numerically integrates over `q0` to obtain `ΔG0(qS,qT)`.
7. Constructs the singlet and triplet surfaces using `ΔGS = ΔG0 + qS` and `ΔGT = ΔG0 + qT`.
8. Writes diagnostic data and 2D/3D surface plots to `results/`.

The ACF subtracts the mean, uses an FFT with zero padding, corrects for the number of overlapping pairs, and is normalized to 1 at zero lag. The stride is determined from the data rather than set manually. The first zero-crossing is a practical sampling choice; it does not guarantee statistically independent samples, especially for other coordinates.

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

