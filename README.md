# Kinoform_Sim

A scalar wave-optics simulation framework for X-ray diffractive lenses, built to study how the focusing performance of a kinoform degrades under realistic conditions: fabrication errors (etch roughness, sidewall taper, zone shrink, height errors) and polychromatic beams.

---

## Overview

Kinoform_Sim propagates coherent scalar wavefields through optical systems composed of sources, apertures, and thin lenses. It supports both 1-D (slit geometry) and 2-D (full transverse plane) simulations.

The repository has three layers, each depending only on the one before it:

1. **`kinoform_sim.optics`** — the core. Builds optics from a design: grid, sources, apertures, lenses, fabrication error models, propagators.
2. **`kinoform_sim.evaluation`** — runs a beam through a lens and measures the focus: metrics, a shared focusing runner, error sweeps, lens and beam comparisons, saving results.
3. **`studies/`** — one folder per study. Each holds a small config file and a short script that imports the package.

---

## Project Structure

```
Kinoform_Sim/
├── pyproject.toml
├── environment.yml
├── src/kinoform_sim/
│   ├── backend.py              # where propagation runs: numpy (CPU) or cupy (CUDA GPU)
│   ├── optics/
│   │   ├── base.py             # SimulationObject, Waveform, Aperture, ThinLens, Propagator
│   │   ├── sources.py          # GaussianBeam, ConstantBeam, PolychromaticWaveform
│   │   ├── apertures.py        # SingleSlit, CircularAperture; analytic DiffractionPatterns
│   │   ├── propagators.py      # AngularSpectrum, ScaledAngularSpectrum (FFT + NUFFT)
│   │   ├── multislice.py       # multislice(): the wave carried through the full lens thickness
│   │   ├── gpu.py              # CuPy versions of the propagators (chirp-z transform for the zoom)
│   │   ├── lenses/
│   │   │   ├── base.py         # CircularLens, XrayLens, PhaseWrappedLens
│   │   │   ├── refractive.py   # OpticalLens, XrayParabolicLens
│   │   │   ├── fzp.py          # FZP
│   │   │   ├── kinoform.py     # Kinoform
│   │   │   └── design.py       # LensDesign: a prescription, independent of the grid
│   │   └── errors/             # fabrication error models
│   │       ├── height.py       # cap_height, cap_floor
│   │       ├── roughness.py    # periodic_etch, random_etch, gaussian_etch
│   │       ├── zones.py        # zone_shift, zone_removal, zone_quantization
│   │       ├── fzp.py          # FZP_sidewall_taper
│   │       └── kinoform.py     # kinoform_sidewall_taper, _zone_shrink, _height_shrink, _zone_warping
│   ├── evaluation/
│   │   ├── metrics.py          # FWHM, focal_efficiency, total_power, Strehl ratio
│   │   ├── runner.py           # GridSpec, focus(), collect_metrics(), focal_window()
│   │   ├── sweep.py            # sweep_error(): one error magnitude against the metrics
│   │   ├── tolerance.py        # tolerances(): the error at which a metric leaves tolerance
│   │   ├── throughfocus.py     # through_focus(): best focus, focal shift, depth of focus
│   │   ├── thicklens.py        # compare_models(): thin-lens model against multislice
│   │   ├── alignment.py        # tilt_sweep(): lens axis not parallel to the beam
│   │   ├── divergence.py       # angular_spread_sweep(), source_distance_scan(): divergent beams
│   │   ├── comparison.py       # compare_lenses(), compare_beams()
│   │   ├── io.py               # save / load sweep and comparison results
│   │   └── system.py           # multi-object propagation, x-z side view
│   ├── plotting/               # sweeps.py, comparison.py, throughfocus.py, thicklens.py, alignment.py, divergence.py, profiles.py
│   ├── config.py               # YAML study configs layered on a baseline
│   ├── interactive.py          # prompt-driven writer of a baseline config
│   └── multilayer/             # multilayer reflectivity (early stub)
├── studies/                    # one folder per study; see studies/README.md
│   ├── baseline.yaml
│   ├── random_etch/  sidewall_taper/  zone_shrink/  height_shrink/  ...
│   ├── lens_comparison/  polychromatic/  combined_errors/
│   ├── through_focus/  tolerance_table/  error_summary/
│   ├── thin_lens_check/  lens_tilt/  beam_divergence/
│   └── ...
└── tests/                      # pytest: checks against analytic results
```

---

## Installation

```bash
conda env create -f environment.yml
conda activate xray
pip install -e .
```

`pip install -e .` makes `kinoform_sim` importable from anywhere, so the studies and tests work without path tricks, and edits to the source take effect immediately.

For the optional GPU backend, add the CuPy wheel that matches the CUDA version on the machine:

```bash
pip install cupy-cuda13x        # CUDA 13; cupy-cuda12x for CUDA 12
# or: pip install -e ".[gpu-cuda13]"
```

---

## Running a study

```bash
python studies/sidewall_taper/run.py              # the sweep described in its config.yaml
python studies/sidewall_taper/run.py -N 20000     # quick look on a coarser grid
python studies/lens_comparison/run.py --dim 2 -N 2048
python studies/polychromatic/run.py --spread 0.5 --samples 15
python studies/lens_tilt/run.py --backend cupy    # propagate on a CUDA GPU (--device 1 for the second one)
```

Every study reads `studies/baseline.yaml` (beam, lens, grid) and its own `config.yaml`, which only states what differs. Results go to `results/` inside the study folder: the numbers first (`.json` / `.npz`), then the figures, plus `config_used.yaml` recording exactly what was run. See [`studies/README.md`](studies/README.md) for the list of studies and the config format.

---

## Using the core directly

### A lens design, built on a grid

```python
from kinoform_sim.optics import LensDesign, AngularSpectrum, random_etch, kinoform_sidewall_taper
from kinoform_sim.evaluation.runner import GridSpec, focus, collect_metrics

design = LensDesign("kinoform", f=0.1, R=1e-4, energy=8e3)     # Si by default
grid   = GridSpec(Lx=3e-4, Lz=10000, N=150_000)                # dim=2 for the full plane

sim  = grid.build()
lens = design.build(sim, errors=[
    (kinoform_sidewall_taper, {"err": 1e-8, "proportion": 1.0}),
    (random_etch, {"max_err": 5e-9, "distribution": "gaussian", "seed": 42}),
])

wave, P_in = focus(lens, AngularSpectrum(sim), design.energy)
print(collect_metrics(P_in, wave, lens, "Kinoform"))
wave.view()
```

### An error sweep

```python
import numpy as np
from kinoform_sim.evaluation.sweep import sweep_error
from kinoform_sim.evaluation.io import save_sweep
from kinoform_sim.plotting.sweeps import plot_sweep_row

result = sweep_error(design, grid, kinoform_sidewall_taper, "err", np.linspace(0, 1e-7, 50),
                     error_kwargs={"proportion": 1.0})
save_sweep(result, "results")
plot_sweep_row(result, "results/taper.png", {"xlabel": "Taper [nm]", "x_scale_factor": 1e9})
```

For a random error model, `seeds=20` repeats every point with 20 random surfaces; the result then holds the mean, the standard deviation and the individual samples, and the plots show the spread as a band.

### A tolerance and a through-focus scan

```python
from kinoform_sim.evaluation.tolerance import tolerances
from kinoform_sim.evaluation.throughfocus import through_focus, depth_of_focus
from kinoform_sim.evaluation.comparison import LensCase
from kinoform_sim.evaluation.runner import focal_window

# the taper at which 10 % of the efficiency is lost
print(tolerances(result, {"focal_efficiency": -0.10})[0]["tolerance"])

# scan the planes around the design focal plane
z = design.f + np.linspace(-5, 5, 101) * depth_of_focus(design)
window = focal_window(design, grid, widths=30)
case = LensCase("Taper 50 nm", design, errors=[(kinoform_sidewall_taper, {"err": 5e-8})])
scan = through_focus(case, grid, z, window)
print(scan.focal_shift, scan.depth_of_focus, scan.nominal["I_max"], scan.best["I_max"])
```

### Thin lens or thick lens

By default a lens is a phase screen on one plane. That assumes the wave does not spread sideways inside the lens, which holds while the lens is thin compared with d²/λ for its smallest lateral feature d. Passing `slice_thickness` carries the wave through the full thickness slice by slice instead (multislice):

```python
from kinoform_sim.evaluation.thicklens import compare_models

wave, P_in = focus(lens, AngularSpectrum(sim), design.energy, slice_thickness=1e-7)   # 100 nm slices
result = sweep_error(design, grid, kinoform_sidewall_taper, "err", values, slice_thickness=1e-7)

comparison = compare_models(LensCase("Kinoform", design), grid, slice_thickness=1e-7)
print(comparison.thin.best["eff"], comparison.thick.best["eff"])
```

`flat_side="upstream"` (default) puts the substrate side towards the beam, `"downstream"` the relief. For the baseline lens (155 nm outer zones, 20 µm thick) the thick model gives 11 % less efficiency than the thin one; for a zone plate or a lens with micrometre zones the two agree. Multislice takes a monochromatic wave.

### Tilted lenses and divergent beams

`focus`, `illuminate` and `through_focus` take three more arguments for a lens that is not aligned with the beam and for a beam that is not a plane wave:

```python
from kinoform_sim.evaluation.alignment import tilt_sweep, tilt_tolerances
from kinoform_sim.evaluation.divergence import angular_samples, angular_spread_sweep, source_distance_scan
from kinoform_sim.evaluation.runner import image_distance

# lens axis 2 mrad off the beam, in the focusing plane
wave, P_in = focus(lens, AngularSpectrum(sim), design.energy, tilt=2e-3, slice_thickness=1e-7)   # multislice
wave, P_in = focus(lens, AngularSpectrum(sim), design.energy, tilt=2e-3)                         # projected thickness

sweep = tilt_sweep(LensCase("Kinoform", design), grid, np.linspace(0, 1e-2, 21))
print(tilt_tolerances(sweep))                 # tilt for a 10 % efficiency loss, per model

# point source 30 m upstream: curved wavefront, focus at f p / (p - f)
wave, P_in = focus(lens, AngularSpectrum(sim), design.energy, source_distance=30.0, distance=image_distance(design.f, 30.0))

# extended source: incoherent beam with an rms angular spread of 0.3 urad
angles, weights = angular_samples(3e-7, design.wavelength, 2 * design.R)
wave, P_in = focus(lens, AngularSpectrum(sim), design.energy, angles=angles, angle_weights=weights)
```

The tilt is computed in the frame of the beam: the beam stays along z and the lens is sheared, each depth z displaced sideways by (z − z_pivot)·tan(tilt), so the focus stays on the grid axis. `pivot` is the depth the lens rotates about (fraction of its thickness, default 0.5); moving it only translates the lens. Without `slice_thickness` the tilted lens is a thin lens of the thickness a straight ray crosses (`projected_thickness`). Tilt is 1-D only, and second-order terms in the angle are dropped. A tilted lens gives a lopsided focus, so `tilt_sweep` measures the FWHM on both sides of the peak (`full_width_half_maximum`); the default `FWHM` doubles the half width on one side, which is exact only for a symmetric focus. An angular spread uses the same field stack as a polychromatic beam, so the two cannot be combined.

### GPU backend

Free-space propagation and the walk through a thick lens can run on a CUDA GPU through CuPy. Nothing else changes: lenses, error models, metrics and plots stay on the CPU, and every function still takes and returns NumPy arrays.

```python
from kinoform_sim import backend

backend.set_backend("cupy")                 # or device=1 for the second GPU; "numpy" switches back
with backend.use_backend("cupy"):           # or only inside a block
    wave, P_in = focus(lens, AngularSpectrum(sim), design.energy, slice_thickness=1e-7)
```

From outside Python: `--backend cupy [--device N]` on any study, or `KINOFORM_SIM_BACKEND=cupy` (and `KINOFORM_SIM_DEVICE=N`) in the environment. The default is `numpy`.

| What moves to the GPU | Agreement with the CPU |
|---|---|
| `angular_spectrum_method` | rounding (1e-15) |
| `multislice`, `projected_thickness` | rounding (1e-13) |
| `scaled_angular_spectrum_method` | 1e-10: the CPU evaluates the zoomed inverse transform with a non-uniform FFT of tolerance 1e-8, the GPU exactly with a chirp-z transform |

Measured on an NVIDIA H100 against a 128-core CPU, on the baseline grid (N = 150000, double precision): one propagation is 10 to 40 times faster, a 21-plane through-focus scan 5 times (thin lens) to 20 times (thick refractive lens), and the whole `lens_tilt` study takes 67 s instead of 17 min. Work that is not propagation is not accelerated: an error sweep of thin lenses at one plane spends its time building the lenses and runs at the same speed, and a 2-D lens comparison gains only a factor of two although its propagations are at least 25 times faster. With a single-precision grid the GPU result is the more accurate one, because the chirp-z transform works in double precision internally.

### The underlying classes

`LensDesign` and `focus` are conveniences; the classes can be used directly.

```python
import xraylib as xrl
from kinoform_sim.optics import SimulationObject, AngularSpectrum, GaussianBeam, Kinoform, LensErrors

E, f, R = 8e3, 0.1, 1e-4
n = xrl.Refractive_Index("Si", E / 1000, 2.329)

sim = SimulationObject(Lx=3e-4, Nx=150_000, Lz=0.2)
propagator = AngularSpectrum(sim)
source = GaussianBeam(energy=E, simulation=sim, z=0, w0=R)
lens = Kinoform(wavelength=source.wavelength, f=f, R=R, n=n, simulation=sim, z=0)
lens.add_error(LensErrors.kinoform_height_shrink, height=0.9, proportion=True)

source.filter(lens)
lens.transform(source)
source.propagate(f, propagator)
```

---

## Key Components

### Simulation domain — `SimulationObject`

Holds the physical box dimensions (`Lx`, `Ly`, `Lz`), the grid resolution (`Nx`, `Ny`), the precision, and the refractive index of the medium. `GridSpec.build()` creates one.

### Wave sources

| Class | Description |
|---|---|
| `GaussianBeam` | TEM₀₀ Gaussian beam parameterised by waist `w0` and photon energy |
| `ConstantBeam` | Uniform plane wave with a plane-wave phase factor `exp(ikz)` |
| `PolychromaticWaveform` | Incoherent spectrum of either beam, propagated one energy at a time |

Energy is supplied in eV; wavelength is derived automatically via `hc/E`.

### Propagators

| Class | Method |
|---|---|
| `AngularSpectrum` | Standard FFT-based angular spectrum method with evanescent filtering and Matsushima–Shimobaba bandwidth limiting |
| `ScaledAngularSpectrum` | Scaled angular spectrum via a type-2 NUFFT (finufft) for zoom-in propagation with magnification factors `Rx`, `Ry ≤ 1` |

`multislice(lens, wave, slice_thickness)` is not a free-space propagator: it carries a wave through the thickness of a lens, alternating the phase of one slice with a vacuum step.

### Apertures

| Class | Description |
|---|---|
| `SingleSlit` | Rectangular transmission mask; 1-D or 2-D |
| `CircularAperture` | Circular binary mask; 2-D only |

The `DiffractionPatterns` class provides closed-form Fraunhofer patterns (single slit 1-D/2-D, Airy disk) for validation.

### Lenses

All lenses inherit from `ThinLens` (a phase-screen model) and use `xraylib` to look up the complex refractive index `n` for a given material and energy.

| Class | `LensDesign` name | Description |
|---|---|---|
| `OpticalLens` | — | Biconvex/biconcave optical lens with lensmaker's equation and parabolic thickness |
| `XrayParabolicLens` | `parabolic` | X-ray parabolic refractive lens; thickness from `(sqrt(r² + f²) − f) / δ` |
| `FZP` | `fzp` | Binary Fresnel zone plate; alternating opaque/transparent zones, configurable diffraction order `p` |
| `Kinoform` | `kinoform` | Blazed diffractive lens; continuous sawtooth phase profile wrapped at `2π` |

FZP and Kinoform both expose `zone_locations`, `zone_left`, `zone_right`, `zone_widths`, `zone_heights`, `mth_zone(m)`, `reshape(zone_left, zone_right)` and `copy(dim)`.

### Fabrication error models — `kinoform_sim.optics.errors`

Each model takes a lens and returns `(updated_profile, error_array)`, the form `ThinLens.add_error()` expects. They are available as plain functions, through the `LensErrors` namespace, and by name through `ERROR_MODELS` / `get_error(name)` (which is how study configs select them).

| Model | Physical error modelled |
|---|---|
| `cap_height` | Incomplete etch — zones fail to reach full design height |
| `cap_floor` | Residual floor — etched valleys retain a non-zero base thickness |
| `periodic_etch` | Deterministic periodic pixel-level height perturbation |
| `random_etch` | Random roughness; supports uniform, Gaussian, Cauchy, and exponential distributions |
| `gaussian_etch` | Spatially Gaussian-weighted random roughness (centre-heavy or edge-heavy) |
| `zone_shift` | Lateral zone wall misplacement — each zone boundary displaced by a per-zone offset |
| `zone_removal` | Partial zone under/over-etch — a radial strip at the inner or outer zone edge is zeroed |
| `zone_quantization` | Replace zone profile with a piecewise-linear anchor interpolation |
| `FZP_sidewall_taper` | Linear sidewall taper on FZP transparent zones |
| `kinoform_sidewall_taper` | Quadratic taper on the rising edge of each kinoform zone |
| `kinoform_zone_shrink` | Radial zone shrink without taper |
| `kinoform_height_shrink` | Per-zone peak height reduction with preserved curvature shape |
| `kinoform_zone_warping` | Resolution-limited zone collapse toward FZP rectangles for thin outer zones |

### Metrics — `kinoform_sim.evaluation.metrics`

| Function | Description |
|---|---|
| `FWHM` | Full-width at half-maximum of the focal intensity (1-D or 2-D radial slice) |
| `total_power` | Integrated intensity over the full simulation window |
| `focal_power` | Integrated intensity within a specified radius of the peak |
| `focal_efficiency` | Ratio of focal power to incident power |
| `strehl_ratio` | Peak intensity ratio of aberrated to ideal lens |
| `max_intensity`, `mean_intensity` | Peak and mean intensity |

---

## Tests

```bash
pytest                  # everything, about two minutes
pytest -m "not slow"    # skip the long 2-D case
```

`tests/test_backend.py` checks the GPU backend against the CPU one and is skipped on a machine without CuPy or a CUDA device.

The tests compare the simulation with analytic results (Fraunhofer and Airy patterns, Gaussian beam propagation, power conservation, FWHM), check every error model, the seed statistics, the tolerance extraction, the through-focus scan, the multislice model, tilted lenses and divergent beams, and verify that each study config is valid. Several also save figures for inspection under `tests/test_figs/`.

---

## Dependencies

| Package | Purpose |
|---|---|
| `numpy` | Array arithmetic |
| `scipy` | FFT, integration, special functions, constants |
| `matplotlib` | Plotting and visualisation |
| `xraylib` | X-ray refractive index lookup |
| `pyfftw` | Fast FFT with plan caching |
| `finufft` | Non-uniform FFT for scaled propagation |
| `numba` | JIT compilation for performance-critical loops |
| `pyyaml` | Study configuration files |
| `pytest` | Tests |
| `cupy` (optional) | GPU backend for propagation and multislice |
