"""Zone-geometry primitives shared by the lens-specific error models.

Each model takes a lens and returns ``(profile, err)`` for :meth:`ThinLens.add_error`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..base import ThinLens
    from ..lenses import FZP, CircularLens, Kinoform

__all__ = ['zone_shift', 'zone_removal', 'zone_quantization']


def zone_shift(lens: Kinoform | FZP, err: float | np.ndarray, verbose=False):
    """Shift each zone's radial boundaries by a per-zone offset.

    Simulates a lateral placement error where zone walls are displaced
    outward (positive ``err``) or inward (negative ``err``). Each zone's
    thickness profile is interpolated at the shifted radii so the overall
    shape is preserved after the shift. ``lens.reshape`` is called to
    update the stored zone boundary arrays.

    Parameters
    ----------
    lens : Kinoform | FZP
        Target diffractive lens.
    err : float or ndarray
        Radial shift applied to each zone boundary [m]. A scalar applies the
        same shift to all zones; a 1-D array of length ``<= m_total`` applies
        per-zone shifts.
    verbose : bool, optional
        Print a warning when the lens profile is being mutated. Default is
        ``False``.

    Returns
    -------
    profile : ndarray
        Updated profile array after zone remapping.
    err : ndarray
        Per-zone shift values as a 1-D array of length ``m_total``.
    """
    m_total = int(np.ceil(lens.zones))
    # cumulative per-zone shift: eps[m] is applied to outer boundary r_m[m]
    if isinstance(err, (int, float)): 
        err = np.full(m_total, err)
        # err[0] = 0.
    else: 
        assert (len(err) <= m_total)
        err = np.asarray(err)

    # eps = np.cumsum(err)

    if lens.dim == 1:
        r = np.abs(lens.grid)
    else:
        X, Y = lens.grid
        r = np.sqrt(X**2 + Y**2)

    profile = np.zeros_like(lens.profile)
    # zone_locations = lens.zone_locations
    r_left_all, r_right_all = lens.zone_left, lens.zone_right#zone_locations[:-1], zone_locations[1:]

    assert (len(err) == len(r_left_all) == len(r_right_all))

    for r_l, r_r, e, in zip(r_left_all, r_right_all, err):
        mask = (r >= r_l) & (r < r_r)
        if not np.any(mask):
            continue

        r_src = r[mask]
        h_src = lens.profile[mask]

        # sort radius/thickness pairs for linear interpolation
        order = np.argsort(r_src)
        r_src, h_src = r_src[order], h_src[order]

        r_l_new, r_r_new = r_l + e, r_r + e
        mask_new = (r >= r_l_new) & (r < r_r_new)
        if not np.any(mask_new):
            continue

        # shift back into the source zone's frame and interpolate
        r_query = r[mask_new] - e

        profile[mask_new] = np.interp(r_query, r_src, h_src)

    # if mutable:
    if verbose: print("Warning: Mutating original lens profile...")

    r_left_new= r_left_all + err
    r_right_new = r_right_all + err
    lens.reshape(r_left_new, r_right_new)
    profile *= lens.aperture_field > 0

    return profile, err


def zone_removal(kinoform: Kinoform, m: int | np.ndarray = -1, err: float | np.ndarray = 0., direction: str ="out", extend=False, remove_last=False, mutable=False) -> tuple[np.ndarray, np.ndarray | None]:
    """Zero out a radial strip at the inner or outer edge of one or more zones.

    Models a partial zone removal (under-etch or over-etch at zone walls)
    where a strip of width ``err`` is set to zero thickness. The strip is
    taken from the outward edge (``direction="out"``) or inward edge
    (``direction="in"``) of each targeted zone.

    Parameters
    ----------
    kinoform : Kinoform
        Target kinoform lens.
    m : int or array-like of int, optional
        Zone index(es) to modify. Negative indices count from the last band.
        Default is ``-1`` (last zone).
    err : float or array-like of float, optional
        Width of the strip to zero out [m] for each targeted zone. A scalar
        applies the same width to all targeted zones. Default is ``0``.
    direction : {"out", "in"}, optional
        Whether to remove from the outer (``"out"``) or inner (``"in"``)
        edge of each zone. Default is ``"out"``.
    extend : bool, optional
        If ``True``, apply the removal to all zones ``m' >= min(m)``.
        Default is ``False``.
    remove_last : bool, optional
        If ``True``, also fully remove the trailing partial zone (the band
        clipped by the aperture boundary). Default is ``False``.
    mutable : bool, optional
        If ``True``, shrink the aperture (``R``, ``aperture_field``,
        ``zone_locations``, ``zone_widths``) to exclude fully-removed outer
        zones. Default is ``False``.

    Returns
    -------
    profile : ndarray
        Updated profile with the selected strips zeroed out.
    errs : ndarray
        Per-zone removal widths as a 1-D float array.

    Raises
    ------
    ValueError
        If ``direction`` is not ``"in"`` or ``"out"``.
    """
    zones = kinoform.zones
    zone_widths = kinoform.zone_widths
    # number of zone bands, including the trailing partial one inside R
    m_total = int(np.ceil(zones))
    if isinstance(m, (int, float)): ms = np.array([m])
    else: ms = np.asarray(m)
    if isinstance(err, (int, float)): errs = np.array([err], dtype=np.float64)
    else: errs = np.asarray(err, dtype=np.float64)

    # convert negative indices to positive equivalents wrt zone bands
    ms = np.where(ms < 0, m_total + ms, ms)
    assert np.all((ms >= 0) & (ms < m_total)), f"m must be in [0, {m_total})"

    if extend:
        m_min = int(np.min(ms))
        ms = np.arange(m_min, m_total)
        if errs.size != ms.size:
            errs = np.append(errs,
                                    np.full(ms.size - errs.size, errs[-1]))

    # ensure the partial last band is fully removed if requested
    if remove_last:
        last = m_total - 1
        if last not in ms:
            ms = np.append(ms, last)
            errs = np.append(errs, 1.1*zone_widths[-1]) # overshoot by 10% for floating point errors
        else:
            errs[ms == last] = 1.1*zone_widths[-1]

    # print(errs)
    assert len(errs) == len(ms), "errs must match m in length (or be scalar)"
    assert np.all(ms < len(zone_widths))

    # band radii, clipped at the physical aperture so the partial zone is handled correctly
    r_m_in = kinoform.zone_left#kinoform.zone_locations[:-1]
    r_m_out = kinoform.zone_right#kinoform.zone_locations[1:]

    if kinoform.dim == 1:
        r = np.abs(kinoform.grid)
    else:
        X, Y = kinoform.grid
        r = np.sqrt(X**2 + Y**2)

    profile = np.array(kinoform.profile)
    # track which bands are fully removed (for aperture mutation)
    removed_full = np.zeros(m_total, dtype=bool)
    for mi, p in zip(ms, errs):
        r_in, r_out = r_m_in[mi], r_m_out[mi]
        # print("Removing...", r_in, r_out)

        width = r_out - r_in
        if p >= width:
            removed_full[mi] = True
            p = width

        if width <= 0: continue   # band lies entirely outside the aperture
        if direction.lower() == "out":
            r_cut = r_in + p
            mask = (r <= r_cut) & (r >= r_in)
        elif direction.lower() == "in":
            r_cut = r_out - p
            mask = (r <= r_out) & (r >= r_cut)
        else:
            raise ValueError(f"direction must be 'in' or 'out', got {direction!r}")
        profile[mask] = 0.

    if mutable:
        # shrink aperture down to the outermost surviving band
        surviving = np.flatnonzero(~removed_full)
        if surviving.size == 0:
            print("Warning: all zones removed; leaving aperture unchanged.")
        else:
            m_last = int(surviving.max())
            # only shrink if the outer tail (m_last+1 .. m_total-1) is fully gone
            if np.all(removed_full[m_last+1:]):
                R_new = float(r_m_out[m_last])
                if R_new < kinoform.R:
                    print("Warning: Shrinking aperture...")
                    kinoform.zones = len(surviving)
            kinoform.reshape(r_m_in[:m_last+1], r_m_out[:m_last+1]-errs[:m_last+1])

    profile = profile * (kinoform.aperture_field > 0)

    return profile, errs


def zone_quantization(lens: Kinoform, points, m : int | np.ndarray=-1) -> tuple[np.ndarray, np.ndarray | None]:
    """Overwrite the profile inside target zones with a piecewise-linear interpolation.

    Within each targeted zone the profile is replaced by the piecewise-linear
    function defined by the supplied anchor ``(radius, height)`` pairs. Zones
    not listed in ``m`` are left untouched.

    Parameters
    ----------
    lens : Kinoform
        Lens whose ``zone_left`` / ``zone_right`` arrays define the bands.
    points : list of array-like, each of shape (K_i, 2)
        One ``(radius, height)`` anchor array per targeted zone. All radius
        values within an entry must lie inside the corresponding zone
        ``[r_left, r_right)``.
    m : int or array-like of int, optional
        Zone indices to quantize. Negative indices count from the last band.
        Must match ``len(points)`` after conversion. Default is ``-1``
        (last zone).

    Returns
    -------
    profile : ndarray
        Updated profile with the selected zones replaced by piecewise-linear
        interpolation.
    err : None
    """

    r_left_all, r_right_all = np.asarray(lens.zone_left), np.asarray(lens.zone_right) #zone_locations[:-1], zone_locations[1:]
    m_total = int(np.ceil(lens.zones))

    ms = np.atleast_1d(np.asarray(m)).astype(int)
    ms = np.where(ms < 0, m_total + ms, ms) #type: ignore
    assert np.all((ms >= 0) & (ms < m_total)), f"m must be in [0, {m_total})"
    ms = np.unique(ms)

    r_left = r_left_all[ms]
    r_right = r_right_all[ms]

    if lens.dim == 1:
        r = np.abs(lens.grid)
    else:
        X, Y = lens.grid
        r = np.sqrt(X**2 + Y**2)

    assert (len(points) == len(ms) == len(r_left) == len(r_right))
    profile = np.array(lens.profile)

    for points, r_l, r_r in zip(points, r_left, r_right):
        rs, hs = points[:,0], points[:,1]
        assert np.all(rs <= r_r) and np.all(rs >= r_l)
        mask = (r >= r_l) & (r < r_r)
        r_mask = r[mask] 

        h_mask = np.interp(r_mask, rs, hs)
        profile[mask] = h_mask

    profile = profile * (lens.aperture_field > 0)
    return profile, None
