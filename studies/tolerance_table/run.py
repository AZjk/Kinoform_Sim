"""Tolerance table: the largest error of each kind a lens can take before the focus degrades.

    python studies/tolerance_table/run.py
    python studies/tolerance_table/run.py sidewall_taper zone_shrink

Reads the saved results of the sweep studies; nothing is simulated here, so run the
sweeps first. For every sweep and lens design it finds the error at which each metric
has changed by the fraction set in config.yaml (default: 10 % efficiency lost, focus
10 % wider). Writes results/tolerances.csv, .json and .md.
"""
import csv
import json
import sys
from pathlib import Path

from kinoform_sim.config import load_config
from kinoform_sim.evaluation.io import _plain, load_sweep
from kinoform_sim.evaluation.tolerance import tolerances

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent


def display(row, scale):
    """Tolerance as text in the units of the sweep's plot axis."""
    value = f"{row['tolerance'] * scale:.3g}"
    return {"ok": value,
            "beyond": f"> {value}",            # still in tolerance at the end of the sweep
            "below": f"< {value}",             # out of tolerance at the first swept value
            "undefined": f">= {value} *"}[row["status"]]


def main():
    config = load_config(HERE / "config.yaml")
    criteria = config["criteria"]
    names = sys.argv[1:] or config.get("studies") or sorted({p.relative_to(STUDIES).parts[0]
                                                            for p in STUDIES.glob("*/results/**/sweep.json")})
    folders = sorted(p.parent for name in names for p in (STUDIES / name / "results").glob("**/sweep.json"))
    if not folders:
        sys.exit("No saved sweeps found. Run a sweep study first, e.g. python studies/sidewall_taper/run.py")

    rows, table = [], {}
    for folder in folders:
        result = load_sweep(folder)
        plot = load_config(folder / "config_used.yaml").get("plot", {})
        scale, unit = plot.get("x_scale_factor", 1.0), plot.get("xlabel", result.param)
        first, last = result.err_values[0] * scale + 0.0, result.err_values[-1] * scale + 0.0   # + 0.0: no "-0"

        for row in tolerances(result, criteria):
            row.update(study=folder.relative_to(STUDIES).parts[0], axis=unit, axis_scale=scale,
                       tolerance_display=display(row, scale), swept=f"{first:.3g} to {last:.3g}",
                       seeds=len(result.seeds) if result.seeds else None)
            rows.append(row)
            key = (row["study"], result.name, row["design"], row["energy"], unit, row["swept"])
            table.setdefault(key, {})[row["metric"]] = row["tolerance_display"]

    # ---- wide table: one line per sweep and design, one column per criterion ----
    metrics = list(criteria)
    headers = ["Sweep", "Design", "Swept quantity", "Swept range"] + [f"{m} {criteria[m]:+.0%}" for m in metrics]
    lines = [[name, design, unit, swept] + [cells.get(m, "-") for m in metrics]
             for (study, name, design, energy, unit, swept), cells in table.items()]
    widths = [max(len(str(line[i])) for line in [headers] + lines) for i in range(len(headers))]

    def fmt(line):
        return "| " + " | ".join(str(cell).ljust(w) for cell, w in zip(line, widths)) + " |"

    text = [fmt(headers), "|" + "|".join("-" * (w + 2) for w in widths) + "|"] + [fmt(line) for line in lines]
    notes = ["", "Tolerances are in the units of the swept quantity.",
             "`> x`: still within tolerance at the largest swept value x.",
             "`< x`: already out of tolerance at the first swept value x.",
             "`>= x *`: the metric could not be measured beyond x (for FWHM: no single peak left)."]
    print("\n".join(text + notes))

    outdir = HERE / "results"
    outdir.mkdir(exist_ok=True)
    (outdir / "tolerances.md").write_text("\n".join(["# Tolerance table", ""] + text + notes) + "\n")
    with open(outdir / "tolerances.json", "w") as file:
        json.dump(_plain({"criteria": criteria, "rows": rows}), file, indent=1)
    columns = ["study", "sweep", "error", "param", "design", "energy", "metric", "change", "reference",
               "threshold", "tolerance", "status", "axis", "axis_scale", "tolerance_display", "swept", "seeds"]
    with open(outdir / "tolerances.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {len(rows)} tolerances to {outdir}/tolerances.csv, .json and .md")


if __name__ == "__main__":
    main()
