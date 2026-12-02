"""Height errors: zones that do not reach their design height or floor.

Each model takes a lens and returns ``(profile, err)`` for :meth:`ThinLens.add_error`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..base import ThinLens
    from ..lenses import FZP, CircularLens, Kinoform

__all__ = ['cap_height', 'cap_floor']


def cap_height(lens: Kinoform | FZP, h: float | np.ndarray, proportion=False) -> tuple[np.ndarray, np.ndarray | None]:
    """Clamp the lens profile to a maximum height (height under-etch / incomplete etch).

    Simulates fabrication defects where zones fail to reach full design
    height. Profile values above the per-zone (or global) ``h_max`` are
    clamped down. ``lens.height`` and ``lens.zone_heights`` are updated in
    place.

    Parameters
    ----------
    lens : Kinoform | FZP
        Target diffractive lens.
    h : float or array-like of float
        Maximum allowed height. A scalar clamps every zone to the same
        value; a 1-D array of length ``n_zones`` applies a per-zone cap.
        If ``proportion=True``, values are interpreted as fractions of
        ``lens.height`` (must lie in ``(0, 1]``); otherwise as absolute
        thicknesses [m].
    proportion : bool, optional
        Interpret ``h`` as a fraction of the full zone height. Default is
        ``False``.

    Returns
    -------
    profile : ndarray
        Updated profile with values clamped to the per-zone maxima.
    h_max : ndarray
        Per-zone maximum heights actually applied [m].
    """
    height = lens.zone_heights
    r_left_all  = np.asarray(lens.zone_left)
    r_right_all = np.asarray(lens.zone_right)
    n_zones     = len(r_left_all)

    h_arr = np.atleast_1d(np.asarray(h, dtype=np.float64))
    if h_arr.size == 1:
        h_arr = np.full(n_zones, float(h_arr[0]))

    assert h_arr.size == n_zones, \
        f"h must be scalar or length-{n_zones} array (got {h_arr.size})"
    assert np.all(h_arr > 0), "all h values must be > 0"

    if proportion:
        assert np.all(h_arr <= 1), "proportion values must lie in (0, 1]"
        h_max = h_arr * height
    else:
        h_max = h_arr

    if lens.dim == 1:
        r = np.abs(lens.grid)
    else:
        X, Y = lens.grid
        r = np.sqrt(X**2 + Y**2)

    profile = lens.profile
    for i in range(n_zones):
        zone_mask = (r >= r_left_all[i]) & (r < r_right_all[i])
        cap_mask = zone_mask & (profile > h_max[i])
        profile[cap_mask] = h_max[i]

    lens.height = float(np.max(h_max))
    lens.zone_heights = np.minimum(lens.zone_heights, h_max)
    return profile, h_max


def cap_floor(lens: Kinoform | FZP, h: float, proportion = False) -> tuple[np.ndarray, np.ndarray | None]:
    """Raise the lens profile to a minimum height (floor / residual layer error).

    Simulates a non-zero residual etch floor where the etched valleys never
    reach zero thickness. All profile values below ``h_min`` are set to
    ``h_min``.

    Parameters
    ----------
    lens : Kinoform | FZP
        Target diffractive lens.
    h : float
        Minimum allowed height. If ``proportion=True``, treated as a
        fraction of ``lens.height`` (must be in ``(0, 1]``); otherwise
        treated as an absolute thickness [m].
    proportion : bool, optional
        Interpret ``h`` as a fraction of the full zone height. Default is
        ``False``.

    Returns
    -------
    profile : ndarray
        Updated profile with values raised to ``h_min``.
    err : None
    """
    assert h > 0
    height = lens.height
    if proportion:
        assert h <= 1
        h_min = h*height
    else:
        h_min = h

    mask = lens.profile < h_min
    profile = lens.profile
    profile[mask] = h_min
    return profile, None
