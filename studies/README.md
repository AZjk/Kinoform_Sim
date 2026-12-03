# Studies

One folder per study. Each holds a `config.yaml` and a `run.py` that imports `kinoform_sim`; nothing here is imported by the package.

```bash
python studies/<study>/run.py                    # run it as configured
python studies/<study>/run.py -N 20000           # coarser grid for a quick look
python studies/<study>/run.py --dim 2 --precision single
python studies/<study>/run.py --config path/to/other.yaml
python studies/<study>/run.py --baseline path/to/other_baseline.yaml
```

Results go to `<study>/results/` (ignored by git): the numbers as `.json` / `.npz`, the figures, and `config_used.yaml` with the fully resolved configuration. A run with `--config` writes to `results/<config name>/` so it does not overwrite the default run.

## What is here

| Study | Question |
|---|---|
| `random_etch` | Random surface roughness against focal efficiency and FWHM, averaged over 20 random surfaces. `config_coarse.yaml` is a second variant: uniform roughness up to 2 µm on the baseline lens. |
| `periodic_etch` | Periodic height perturbation. |
| `sidewall_taper` | Taper on the vertical wall of each kinoform zone. |
| `zone_shrink` | Radial shrinkage of every kinoform zone. |
| `height_shrink` | Zones reaching only a fraction of their design height. |
| `cap_height` | Zones cut off below their design height. |
| `cap_floor` | Etched valleys keeping a floor of material. |
| `zone_warping` | Writing-beam width collapsing thin outer zones. |
| `combined_errors` | A kinoform and a zone plate with a realistic stack of errors at once, manufactured 20 times to give the spread. |
| `lens_comparison` | Parabolic lens, zone plate and kinoform side by side. `config_manufactured.yaml` compares an ideal and a manufactured kinoform. |
| `polychromatic` | The same lens under a monochromatic and a polychromatic beam. |
| `lens_profiles` | Thickness profiles of the ideal lenses. |
| `sideview` | Intensity in the x-z plane through the lens to the focus. |
| `aperture_height` | Diffraction behind a slit as its height changes. |
| `through_focus` | Where each lens actually focuses: focal shift, depth of focus, and every metric at z = f and at best focus. `config_polychromatic.yaml` does the same for beams of increasing bandwidth. |
| `error_summary` | One figure combining every sweep already run. Reads saved results; simulates nothing. |
| `tolerance_table` | The error budget: for every sweep already run, the largest error before efficiency drops or the focus widens by a set fraction. Reads saved results; simulates nothing. |

## Configuration

`baseline.yaml` defines the beam, the lens and the grid shared by all studies. A study's `config.yaml` is merged on top of it, so it only states what differs:

```yaml
grid: {N: 200000}        # everything else in grid: comes from the baseline
lens: {f: 1.0}           # likewise
```

To change the baseline for every study, edit `baseline.yaml`, or write another one (`python -m kinoform_sim.interactive my_baseline.yaml` asks for the values) and pass it with `--baseline`.

Numbers may be written as `1.0e-7` or `1e-7`.

### Error sweeps

The eight sweep studies share one driver, `kinoform_sim.evaluation.sweep.run_sweep`, and differ only in their config:

```yaml
name: Sidewall Taper                    # used in titles and file names
error: kinoform_sidewall_taper          # a model from kinoform_sim.optics.errors
sweep: {param: err, start: 0.0, stop: 1.0e-7, num: 50}
#       param is the argument of the model being swept.
#       Alternatives: `values: [..]`, or add `scale: log` for logarithmic spacing.
error_kwargs: {proportion: 1.0}         # other arguments of the model, held fixed

designs:                                # lenses to sweep; omit to use the baseline lens
  - {label: High-Resolution, f: 0.1, R: 1.0e-4}
  - {label: Low-Resolution, f: 1.0, R: 5.0e-5}

metrics: [focal_efficiency, FWHM]       # default; also strehl_ratio, max_intensity, ...
seeds: 20                               # random error models only: repeat every point with seeds
                                        # 0..19 (or list them); results hold mean, std and samples
energies: [8000.0, 8100.0]              # optional: illuminate off the design energy
dispersive: false                       # true = refractive index follows the illumination energy

plot:
  style: split                          # split = efficiency + one FWHM panel per design; row = one panel per metric
  xlabel: "Taper [nm]"
  x_scale_factor: 1.0e+9                # metres -> nanometres on the axis
  sample_profile: true                  # also draw the lens profile at the middle sweep value
  slices: 8                             # also keep and draw 8 focal intensity cuts
```

Other `plot` keys: `title`, `xscale`, `yscale`, `xlim`, `ylim`, `ylim_spread` (y-range as a fraction around the error-free value), `invert_x`.

A sweep should start at the error-free lens and move away from it. `tolerance_table` reads each curve in that order and reports the first point where a metric leaves tolerance.

### Through-focus scans

```yaml
scan:
  half_range_dof: 6     # scan f +/- this many depths of focus, 2*lambda*(f/2R)^2 ...
  # half_range: 2.0e-3  # ... or give the half range in metres
  num: 121              # number of planes
  widths: 30            # transverse window, in FWHM of the ideal focus

cases:                  # each case is the baseline lens plus what it lists
  - {name: Ideal}
  - name: Taper 50 nm
    errors: [{model: kinoform_sidewall_taper, err: 5.0e-8, proportion: 1.0}]
  - {name: Poly +/-0.3%, spectrum: {spread_pct: 0.3, samples: 21}}
```

### Lenses with errors

Wherever a config lists lenses (`lenses:` in `lens_comparison`, `lens:` in `polychromatic`), fabrication errors are a list of model names with their arguments, applied in order:

```yaml
lenses:
  - name: Manufactured
    type: kinoform                      # kinoform | fzp | parabolic
    zone_height: null                   # optional lens options: zone_height, full, p
    display_zones: 5                    # outer zones shown in the profile panel
    errors:
      - {model: kinoform_height_shrink, height: 0.9, proportion: true}
      - {model: random_etch, max_err: 5.0e-9, distribution: gaussian, seed: 42}
```

## Adding a study

1. Copy the folder of the closest existing study.
2. Edit `config.yaml`.
3. If the study needs logic a config cannot express, write it in `run.py` using the package directly. `combined_errors/run.py` is the example: it builds per-zone error values from the lens before applying them.

For a new sweep of an existing error model, steps 1 and 2 are all there is.
