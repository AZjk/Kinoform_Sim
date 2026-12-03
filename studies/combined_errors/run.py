"""Combined errors: a kinoform and a zone plate with a realistic stack of fabrication errors.

    python studies/combined_errors/run.py
    python studies/combined_errors/run.py -N 50000

Each lens gets its manufactured profile drawn over the ideal one, and the focal
intensities are overlaid. Unlike the sweeps, the error stack here is built in Python
(`fixed_errors`, `random_errors`), because the per-zone values depend on the lens.

With `seeds: n` in the config every lens is manufactured n times with different random
numbers, and the mean and spread of each metric are reported. The figures show the
first of them.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from kinoform_sim.config import design_from_config, grid_from_config, load_study, save_config
from kinoform_sim.evaluation.io import _plain
from kinoform_sim.evaluation.runner import collect_metrics, focus, print_comparison
from kinoform_sim.optics import (AngularSpectrum, Kinoform, FZP_sidewall_taper, cap_floor, cap_height,
                                 kinoform_height_shrink, kinoform_sidewall_taper, kinoform_zone_shrink,
                                 random_etch)
from kinoform_sim.plotting.profiles import lens_error_profile


def fixed_errors(lens, height, seed):
    """The same error on every zone. `height` is the manufactured zone height [m]."""
    roughness = (random_etch, {"max_err": 5e-8, "interval": 1, "distribution": "gaussian", "seed": seed})
    if isinstance(lens, Kinoform):
        return [(kinoform_height_shrink, {"height": height, "proportion": False}),
                (kinoform_zone_shrink, {"err": 1e-8}),
                (kinoform_sidewall_taper, {"err": 1e-8, "proportion": 1., "zone_shift": False}),
                (cap_height, {"h": 0.97*height, "proportion": False}),
                (cap_floor, {"h": 0.02, "proportion": True}),
                roughness]
    return [(FZP_sidewall_taper, {"err": 1e-8, "proportion": 1.0}),
            (cap_floor, {"h": 0.02, "proportion": True}),
            (cap_height, {"h": height, "proportion": False}),
            roughness]


def random_errors(lens, height, seed, sigma_fraction=0.1):
    """Zone-to-zone scatter: each zone draws its own height, shrink and taper."""
    rng = np.random.default_rng(seed)
    n_zones = len(lens.zone_heights)
    per_zone_heights = np.clip(rng.normal(loc=height, scale=sigma_fraction*height, size=n_zones),
                               0, lens.zone_heights)
    roughness = (random_etch, {"max_err": 5e-8, "interval": 1, "distribution": "gaussian", "seed": seed})

    if isinstance(lens, Kinoform):
        shrink_mag, taper_mag = 2e-8, 4e-8
        per_zone_shrink = rng.normal(loc=shrink_mag, size=n_zones, scale=5*sigma_fraction*shrink_mag)
        per_zone_taper = rng.normal(loc=taper_mag, size=n_zones, scale=5*sigma_fraction*taper_mag)
        return [(kinoform_height_shrink, {"height": per_zone_heights, "proportion": False}),
                (kinoform_zone_shrink, {"err": per_zone_shrink}),
                (kinoform_sidewall_taper, {"err": per_zone_taper, "proportion": 1., "zone_shift": False}),
                (cap_height, {"h": 0.95 * per_zone_heights, "proportion": False}),
                (cap_floor, {"h": 0.025, "proportion": True}),
                roughness]
    return [(cap_height, {"h": per_zone_heights, "proportion": False}),
            (FZP_sidewall_taper, {"err": 1e-8, "proportion": 1.0}),
            (cap_floor, {"h": 0.05, "proportion": True}),
            roughness]


def main():
    config, outdir = load_study(Path(__file__).parent, description=__doc__.splitlines()[0])
    grid = grid_from_config(config)
    seed = config.get("seed", 42)
    seeds = [seed + k for k in range(int(config.get("seeds") or 1))]

    def error_stack(ideal, height, seed):
        if config.get("errors", "fixed") == "random":
            return random_errors(ideal, height, seed, config.get("sigma_fraction", 0.1))
        return fixed_errors(ideal, height, seed)

    metrics_list, focal_waves, per_seed = [], [], {}
    for entry in config["lenses"]:
        design = design_from_config(config, {"type": entry["type"]})
        # `name` tells apart two lenses of the same type (e.g. one kinoform at two heights)
        label = entry.get("name", f"Manufactured {design.name}")
        stem = entry["name"].replace(" ", "_").replace(":", "to") if "name" in entry else design.name

        # the error stack is sized from the ideal lens: zone count and outermost zone width
        ideal = design.build(grid.build())
        height = entry["aspect_ratio"] * ideal.zone_widths[-1]

        fig, ax = plt.subplots(figsize=(6, 4))
        lens_error_profile(design, grid, error_stack(ideal, height, seeds[0]), ax=ax, r_limit=True, show=True,
                           title=f"Manufactured {design.name} Profile (Aspect Ratio ~{entry['ideal_aspect_ratio']}:1)",
                           savepath=outdir / f"{stem}_manufactured_profile.png")
        plt.close(fig)

        per_seed[label] = []
        for k, s in enumerate(seeds):
            simulation = grid.build()
            lens = design.build(simulation, errors=error_stack(ideal, height, s))
            wave, P_in = focus(lens, AngularSpectrum(simulation), design.energy, w0=config["beam"].get("w0"))
            metrics = collect_metrics(P_in, wave, lens, label)
            per_seed[label].append({"seed": s, **metrics})

            if k == 0:  # the first lens is the one shown in the table and the figures
                h, outer_width = lens.zone_heights[-1], lens.zone_widths[-1]
                print(f"[{label}] Outer zone height: {h}")
                print(f"[{label}] Outer zone width: {outer_width}")
                print(f"[{label}] Outer zone aspect ratio: {h/outer_width}")
                metrics["zone_height"], metrics["aspect_ratio"] = float(h), float(h / outer_width)
                metrics_list.append(metrics)
                focal_waves.append((label, wave))

    print_comparison(metrics_list)

    statistics = {}
    if len(seeds) > 1:
        print(f"\nOver {len(seeds)} seeds (mean +/- std, [min, max]):")
        for label, runs in per_seed.items():
            statistics[label] = {}
            for key in ("fwhm", "I_max", "eff"):
                values = np.array([run[key] for run in runs], dtype=float)
                statistics[label][key] = {"mean": np.nanmean(values), "std": np.nanstd(values),
                                          "min": np.nanmin(values), "max": np.nanmax(values)}
                st = statistics[label][key]
                print(f"  {label:<24}{key:<7}{st['mean']:.4e} +/- {st['std']:.2e}   [{st['min']:.4e}, {st['max']:.4e}]")

    # save the numbers, then draw the overlaid focal cuts
    import json
    with open(outdir / "metrics.json", "w") as file:
        json.dump(_plain({"first_seed": metrics_list, "per_seed": per_seed, "statistics": statistics}),
                  file, indent=1)
    np.savez_compressed(outdir / "focal_cuts.npz",
                        **{f"{label}/{key}": value for label, wave in focal_waves
                           for key, value in (("x", np.asarray(wave.grid)), ("I", np.asarray(wave.intensity())))})
    save_config(config, outdir / "config_used.yaml")

    reference = design_from_config(config)
    scale = reference.R / 2
    cmap_cycle = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for i, ((label, wave), m) in enumerate(zip(focal_waves, metrics_list)):
        x, I = np.asarray(wave.grid), np.asarray(wave.intensity())
        ax.plot(x * 1e6, I, color=cmap_cycle(i), label=label)
        fwhm = m.get("fwhm")
        if fwhm is not None and np.isfinite(fwhm):
            scale = fwhm
            ax.axhline(0.5 * I.max(), color=cmap_cycle(i), lw=0.8, ls=":", alpha=0.6)
            ax.axvspan(-fwhm / 2 * 1e6, fwhm / 2 * 1e6, color=cmap_cycle(i), alpha=0.1)

    ax.set(xlabel=r"x $[\mu m]$", ylabel="Intensity", xlim=(-10*scale*1e6, 10*scale*1e6),
           title=rf"Focal intensity (E={reference.energy/1000} keV, f={reference.f} m, R={reference.R*1e6:.0f} $\mu$m)")
    ax.legend(fontsize=8)
    out = outdir / "aberrated_lens_focal_slice.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved focal slice plot to {out}")


if __name__ == "__main__":
    main()
