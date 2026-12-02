"""Errors specific to Fresnel zone plates.

Each model takes a lens and returns ``(profile, err)`` for :meth:`ThinLens.add_error`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..base import ThinLens
    from ..lenses import FZP, CircularLens, Kinoform

__all__ = ['FZP_sidewall_taper']


def FZP_sidewall_taper(FZP: FZP, err: float | np.ndarray, proportion=1.) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply a linear sidewall taper to the transparent zones of an FZP.

    Simulates sloped zone walls produced by imperfect etching: instead of
    vertical walls, each transparent zone rises linearly from zero at its
    inner edge and falls linearly to zero at its outer edge, over a taper
    width of ``proportion * err`` on each side.

    Parameters
    ----------
    FZP : FZP
        Target Fresnel zone plate lens.
    err : float or array-like of float
        Taper half-width [m] for each transparent zone. A scalar applies the
        same taper to every zone; an array must have one entry per transparent
        zone.
    proportion : float, optional
        Fraction of ``err`` actually applied as the taper width. Default is
        ``1.0`` (full ``err``).

    Returns
    -------
    profile : ndarray
        Updated profile with linear sidewall tapers applied to transparent
        zones.
    errs : ndarray
        Per-zone taper widths as a 1-D float array.
    """
    zone_locations = np.array(FZP.zone_locations)
    # Transparent-zone boundaries.
    # zone_locations = [0, r_1, r_2, r_3, ...].
    # positive=True : transparent bands have odd r_z index → left edges at
    #   zone_locations[1::2], right edges at zone_locations[2::2].
    # positive=False: transparent bands have even r_z index → left edges at
    #   zone_locations[0::2], right edges at zone_locations[1::2].
    #   The innermost left edge is r=0; skip it to avoid a zero-width taper.
    if FZP.positive:
        r_left  = zone_locations[1::2]
        r_right = zone_locations[2::2]
    else:
        r_left  = zone_locations[0::2][1:]   # skip the r=0 centre boundary
        r_right = zone_locations[1::2]

    n_zones = min(len(r_left), len(r_right))
    r_left  = r_left[:n_zones]
    r_right = r_right[:n_zones]

    errs = np.atleast_1d(np.asarray(err, dtype=float))
    if errs.size == 1:
        errs = np.full(n_zones, float(errs[0]))
    assert errs.size == n_zones, \
        f"err length {errs.size} does not match {n_zones} transparent zones"

    r_start = np.maximum(r_left  - proportion * errs, 0.)
    r_end   = r_right + proportion * errs

    if FZP.dim == 1:
        r = np.abs(FZP.grid)
    else:
        X, Y = FZP.grid
        r = np.sqrt(X**2 + Y**2)

    heights      = FZP.zone_heights
    profile = np.array(FZP.profile)

    for i, (r1, r2, r3, r4) in enumerate(zip(r_start, r_left, r_right, r_end)):
        if r2 > r1:
            mask_left  = (r >= r1) & (r < r2)
            r_mask     = r[mask_left]
            profile[mask_left] = heights[i] / (r2 - r1) * (r_mask - r1)

        if r4 > r3:
            mask_right = (r >= r3) & (r < r4)
            r_mask     = r[mask_right]
            profile[mask_right] = -heights[i] / (r4 - r3) * (r_mask - r4)

    return profile, errs
