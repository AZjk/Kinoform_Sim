"""Tolerances from error sweeps: how large an error a lens can take before a metric degrades.

A sweep gives a curve; a fabrication decision needs a number. :func:`tolerances` reads
that number off each curve: the error magnitude at which a metric has changed by a given
fraction of its error-free value.
"""
from __future__ import annotations

import numpy as np

__all__ = ["DEFAULT_CRITERIA", "crossing", "tolerances"]

#: metric -> relative change that counts as out of tolerance (negative = a drop)
DEFAULT_CRITERIA = {"focal_efficiency": -0.10, "FWHM": +0.10}


def crossing(err_values, values, threshold, rising):
    """First error value, in sweep order, at which `values` passes `threshold`.

    The sweep is assumed to start at (or near) the error-free lens and move away from
    it. `rising` says whether the metric fails by going above the threshold (FWHM) or
    below it (efficiency). Returns ``(error_value, status)``:

    - "ok":        crossed inside the sweep; linearly interpolated between the two points
    - "beyond":    never crossed; the tolerance is larger than the last swept value
    - "below":     already out of tolerance at the first swept value
    - "undefined": the metric could not be evaluated where it would have crossed

    A metric that cannot be evaluated (nan, e.g. no FWHM left to measure) counts as failed.
    """
    err_values, values = np.asarray(err_values, dtype=float), np.asarray(values, dtype=float)
    failed = ~np.isfinite(values) | ((values > threshold) if rising else (values < threshold))
    if not failed.any():
        return float(err_values[-1]), "beyond"
    j = int(np.argmax(failed))
    if j == 0:
        return float(err_values[0]), "below"
    if not np.isfinite(values[j]):
        # no value to interpolate to: the last good point is the best statement available
        return float(err_values[j - 1]), "undefined"
    fraction = (threshold - values[j - 1]) / (values[j] - values[j - 1])
    return float(err_values[j - 1] + fraction * (err_values[j] - err_values[j - 1])), "ok"


def tolerances(result, criteria=None) -> list[dict]:
    """Tolerance of every series of a :class:`~kinoform_sim.evaluation.sweep.SweepResult`.

    `criteria` maps a metric to the relative change that counts as out of tolerance,
    e.g. ``{"focal_efficiency": -0.10, "FWHM": +0.10}`` for a 10 % efficiency loss and
    a 10 % wider focus. Each returned row holds the sweep, design, energy, metric, its
    error-free `reference`, the `threshold` it must not pass, and the `tolerance` (in
    the units of the swept parameter) with its `status` (see :func:`crossing`).
    """
    criteria = DEFAULT_CRITERIA if criteria is None else criteria
    rows = []
    for series in result.series:
        for metric, change in criteria.items():
            if metric not in series.values:
                continue
            reference = series.reference[metric]
            row = {"sweep": result.name, "error": result.error, "param": result.param,
                   "design": series.design, "energy": series.energy, "metric": metric,
                   "change": change, "reference": reference}
            if reference is None or not np.isfinite(reference):
                rows.append({**row, "threshold": np.nan, "tolerance": np.nan, "status": "undefined"})
                continue
            threshold = reference * (1 + change)
            value, status = crossing(result.err_values, series.values[metric], threshold, rising=change > 0)
            rows.append({**row, "threshold": threshold, "tolerance": value, "status": status})
    return rows
