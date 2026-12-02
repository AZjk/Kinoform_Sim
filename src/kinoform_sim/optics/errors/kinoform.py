"""Errors specific to kinoforms, built on the zone primitives.

Each model takes a lens and returns ``(profile, err)`` for :meth:`ThinLens.add_error`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import zones

if TYPE_CHECKING:
    from ..base import ThinLens
    from ..lenses import FZP, CircularLens, Kinoform

__all__ = ['kinoform_sidewall_taper', 'kinoform_zone_shrink', 'kinoform_height_shrink', 'kinoform_zone_warping']


def kinoform_sidewall_taper(kinoform: Kinoform, err: float | np.ndarray, proportion=1., zone_shift=False, reshape=False) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply a positive sidewall taper to the rising edge of each kinoform zone.

    Simulates sloped inner zone walls caused by finite etch resolution. The
    leading (low-height) edge of each zone is replaced by a taper that rises
    from zero to the design height over a width of ``proportion * err``.
    The taper shape within each zone is fitted as a quadratic through the
    zone's boundary points and the original midpoint height.

    Internally this calls :meth:`zone_removal` (or :meth:`zone_shift` when
    ``zone_shift=True``) to clear the region that will be tapered, then
    constructs the taper via :meth:`zone_quantization`.

    Parameters
    ----------
    kinoform : Kinoform
        Target kinoform lens.
    err : float or array-like of float
        Taper width [m] for each zone. A scalar applies the same taper to
        all zones; an array must have one entry per zone.
    proportion : float, optional
        Fraction of ``err`` applied as the actual taper extent. Default is
        ``1.0``.
    zone_shift : bool, optional
        If ``True``, use :meth:`zone_shift` to generate the initial removal
        instead of :meth:`zone_removal`. Default is ``False``.
    reshape : bool, optional
        Reserved for future use. Default is ``False``.

    Returns
    -------
    profile : ndarray
        Updated profile with tapered zone walls.
    errs : ndarray
        Per-zone taper widths as a 1-D float array.
    """

    r_left_all = np.asarray(kinoform.zone_left)
    r_right_all = np.asarray(kinoform.zone_right)

    if zone_shift:
        errs = kinoform.add_error(zones.zone_shift, err=err)
    else:
        errs = kinoform.add_error(zones.zone_removal, err=err, m=0, extend=True, direction="in", remove_last=False, mutable=True)

    assert errs is not None


    r_taper_start = np.asarray(kinoform.zone_right) #np.array(kinoform.zone_locations[:-1])
    assert len(errs) == len(r_taper_start)
    r_taper_end = r_taper_start + proportion*errs

    # print(r_left_all[-5:], r_right_all[-5:], r_taper_start[-5:], r_taper_end[-5:], sep="\n")

    if kinoform.dim == 1:
        r = np.abs(kinoform.grid)
    else:
        X, Y = kinoform.grid
        r = np.sqrt(X**2 + Y**2)

    heights = kinoform.zone_heights 
    profile = np.asarray(kinoform.profile)

    points = []
    ms_target = []

    if np.count_nonzero(errs) != 0:
        if not zone_shift:
            # kinoform.reshape(kinoform.zone_left, r_taper_end)

            for mi, (r_l, r_r, r_r_new) in enumerate(zip(r_left_all, r_right_all, r_taper_start)):
                if r_r_new <= r_l:
                    continue

                new_mask = (r.ravel() >= r_l) & (r.ravel() < r_r_new)
                new_r    = r.ravel()[new_mask]
                n_new    = new_r.size
                height = heights[mi]

                if n_new == 0:
                    points.append(np.column_stack([[r_l, r_r_new], [0., height]]))
                    ms_target.append(mi)
                    continue

                r_mid  = 0.5 * (r_l + r_r)
                h_mid = profile.flat[np.argmin(np.abs(r_mid-r))] #(np.sqrt(r_mid**2 + kinoform.f**2) - kinoform.f) / kinoform.delta % height

                assert r_r > r_l,      f"zone {mi}: degenerate original zone [{r_l:.3e}, {r_r:.3e})"
                assert r_r_new > r_l,  f"zone {mi}: new zone has zero width (r_l={r_l:.3e}, r_r_new={r_r_new:.3e})"
                assert 0. <= h_mid <= height, \
                    f"zone {mi}: midpoint height {h_mid:.3e} outside [0, {height:.3e}]"

                r_pts = np.array([r_l, 0.5*(r_l + r_r_new), r_r_new])
                h_pts = np.array([0.,  h_mid,           height])
                coeffs = np.polyfit(r_pts, h_pts, 2)

                interior_r = np.sort(new_r)
                interior_h = np.clip(np.polyval(coeffs, interior_r), 0., height)

                assert interior_r[0] >= r_l and interior_r[-1] < r_r_new, \
                    f"zone {mi}: interior radii out of bounds [{r_l:.3e}, {r_r_new:.3e})"

                zone_pts = np.column_stack([
                    np.concatenate([[r_l], interior_r, [r_r_new]]),
                    np.concatenate([[0.],  interior_h,  [height]]),
                ])
                points.append(zone_pts)
                ms_target.append(mi)

            if ms_target:
                profile, _ = zones.zone_quantization(kinoform, points, m=np.array(ms_target))

    for r1, r2, height in zip(r_taper_start, r_taper_end, heights):
        if r2 <= r1:
            continue
        mask = (r <= r2) & (r >= r1)
        r_mask = r[mask]
        taper = -height / (r2 - r1) * (r_mask - r2)
        profile[mask] = taper

    kinoform.reshape(r_left_all, r_taper_end)

    return profile, errs


def kinoform_zone_shrink(kinoform: Kinoform, err: float | np.ndarray, direction="out") -> tuple[np.ndarray, np.ndarray | None]:
    """Shrink each kinoform zone radially without applying a taper.

    Removes a strip of width ``err`` from each zone (via
    :meth:`kinoform_sidewall_taper` with ``proportion=0``) and then
    optionally shifts the remaining zones outward (``direction="out"``) via
    :meth:`zone_shift`.

    Parameters
    ----------
    kinoform : Kinoform
        Target kinoform lens.
    err : float or array-like of float
        Radial shrink width [m] per zone.
    direction : {"out", "in"}, optional
        After shrinking, shift zones outward (``"out"``) via
        :meth:`zone_shift`. If ``"in"`` (or any other value), the shift step
        is skipped. Default is ``"out"``.

    Returns
    -------
    profile : ndarray
        Updated ``kinoform.profile`` after shrinking.
    errs : ndarray or None
        Per-zone shift values from :meth:`zone_shift`, or ``None`` if no
        shift was applied.
    """
    errs = kinoform.add_error(kinoform_sidewall_taper, err=err, proportion=0., zone_shift=False)
    if direction == "out":
        errs = kinoform.add_error(zones.zone_shift, err=err)
    return kinoform.profile, errs


def kinoform_height_shrink(kinoform: Kinoform, height: float | np.ndarray, proportion=True) -> tuple[np.ndarray, np.ndarray | None]:
    """Reduce the peak height of each kinoform zone while preserving zone boundaries.

    Simulates a systematic height under-etch where each zone reaches only a
    fraction (or absolute value) of its design height. The profile within
    each zone is refit as a quadratic through ``(r_l, 0)``,
    ``(r_mid, h_mid_scaled)``, ``(r_r, target_height)`` so that the
    curvature shape is preserved under the rescaling.

    Parameters
    ----------
    kinoform : Kinoform
        Target kinoform lens.
    height : float or array-like of float
        Target peak height for each zone. If ``proportion=True`` (default),
        treated as a fraction of each zone's ``zone_heights`` entry (must be
        in ``[0, 1]``). If ``proportion=False``, treated as an absolute
        thickness [m]. A scalar applies the same value to all zones; a 1-D
        array of length ``n_zones`` applies per-zone targets. Each value must
        lie in ``[0, zone_heights[i]]``.
    proportion : bool, optional
        Interpret ``height`` as a fraction of the full design height per zone.
        Default is ``True``.

    Returns
    -------
    profile : ndarray
        Updated profile with rescaled zone heights.
    heights : ndarray
        Per-zone target heights as a 1-D float array of length ``n_zones``.
    """
    r_left_all  = np.asarray(kinoform.zone_left)
    r_right_all = np.asarray(kinoform.zone_right)

    n_zones     = len(r_left_all)

    if kinoform.dim == 1:
        r = np.abs(kinoform.grid)
    else:
        X, Y = kinoform.grid
        r = np.sqrt(X**2 + Y**2)

    h_full  = kinoform.zone_heights
    heights = np.atleast_1d(np.asarray(height, dtype=np.float64))
    if proportion: heights = heights*h_full
    if heights.size == 1:
        heights = np.full(n_zones, float(heights[0]))
    assert heights.size == n_zones, \
        f"height must be scalar or length-{n_zones} array (got {heights.size})"
    assert np.all((heights >= 0.) & (heights <= h_full)), \
        f"height values must lie in [0, {h_full:.3e}]"


    profile   = np.asarray(kinoform.profile)
    points    = []
    ms_target = []

    for mi, (r_l, r_r, h_target) in enumerate(zip(r_left_all, r_right_all, heights)):
        if r_r <= r_l:
            continue

        zone_mask = (r.ravel() >= r_l) & (r.ravel() < r_r)
        n_zone    = int(np.sum(zone_mask))

        if n_zone == 0:
            points.append(np.column_stack([[r_l, r_r], [0., h_target]]))
            ms_target.append(mi)
            continue

        r_mid       = 0.5 * (r_l + r_r)
        h_mid_orig  = float(profile.flat[np.argmin(np.abs(r - r_mid))])
        scale       = h_target / h_full[mi] if h_full[mi] > 0 else 0.
        h_mid       = np.clip(h_mid_orig * scale, 0., h_target)

        assert 0. <= h_mid <= h_target, \
            f"zone {mi}: midpoint height {h_mid:.3e} outside [0, {h_target:.3e}]"


        r_pts  = np.array([r_l, r_mid, r_r])
        h_pts  = np.array([0.,  h_mid, h_target])
        coeffs = np.polyfit(r_pts, h_pts, 2)

        zone_r = np.sort(r.ravel()[zone_mask])
        zone_h = np.clip(np.polyval(coeffs, zone_r), 0., h_target)

        assert zone_r[0] >= r_l and zone_r[-1] < r_r, \
            f"zone {mi}: interior radii out of bounds [{r_l:.3e}, {r_r:.3e})"

        zone_pts = np.column_stack([
            np.concatenate([[r_l], zone_r, [r_r]]),
            np.concatenate([[0.],  zone_h, [h_target]]),
        ])
        points.append(zone_pts)
        ms_target.append(mi)

    if ms_target:
        profile, _ = zones.zone_quantization(kinoform, points, m=np.array(ms_target))

    kinoform.zone_heights = heights

    return profile, heights


def kinoform_zone_warping(kinoform: Kinoform, R_min=None, R_max=None, beam_width=1e-8) -> tuple[np.ndarray, np.ndarray | None]:
    """Warp thin outer kinoform zones toward an FZP-like rectangular profile.

    Simulates the resolution limit of the fabrication process: zones whose
    width approaches ``beam_width`` can no longer be lithographically
    resolved as smooth ramps and instead collapse toward binary (FZP-like)
    rectangles. The warping is achieved by resampling each targeted zone with
    only ``ns = floor(zone_width / beam_width)`` interior anchors and
    applying a logistic-weighted sampling so that the piecewise-linear fill
    from :meth:`zone_quantization` flattens as ``zone_width -> beam_width``.

    Endpoint anchor heights are taken directly from the current
    ``kinoform.profile`` (no artificial 0/h endpoints are imposed), so
    the error is additive on top of any previously applied perturbations.

    Parameters
    ----------
    kinoform : Kinoform
        Target kinoform lens.
    R_min : float or None, optional
        Inner radius boundary [m] of the zone range to warp. Zones with
        ``zone_left < R_min`` are skipped. Default is ``0`` (all zones).
    R_max : float or None, optional
        Outer radius boundary [m] of the zone range to warp. Zones with
        ``zone_left >= R_max`` are skipped. Default is ``kinoform.R``
        (all zones).
    beam_width : float, optional
        Minimum resolvable feature size [m] of the fabrication process.
        Zones narrower than this are fully collapsed to a rectangle.
        Default is ``1e-8`` m.

    Returns
    -------
    profile : ndarray
        Updated profile with warped zone shapes.
    err : None
    """
    h = kinoform.height
    R = kinoform.R

    zone_widths = np.asarray(kinoform.zone_widths)

    r_left_all, r_right_all = np.asarray(kinoform.zone_left), np.asarray(kinoform.zone_right)#zone_locations[:-1], zone_locations[1:]

    m_total = int(np.ceil(kinoform.zones))
    ms = np.arange(m_total)

    if kinoform.dim == 1:
        r = np.abs(kinoform.grid)
    else:
        X, Y = kinoform.grid
        r = np.sqrt(X**2 + Y**2)

    if R_min is None: R_min = 0
    if R_max is None: R_max = R
    # mask1 = (zone_widths < max_width) & (zone_widths >= min_width)
    mask = (r_left_all < R_max) & (r_left_all >= R_min)

    # per-zone anchor count: thinner zones get fewer interior samples,
    # so the piecewise-linear fill flattens toward a rectangle.
    beam_width = min(beam_width, zone_widths[-1])
    ns = np.floor(zone_widths / beam_width).astype(int)
    # print(ns)

    profile = np.asarray(kinoform.profile)
    points = []
    ms_target = ms[mask]
    r_left, r_right = r_left_all[mask], r_right_all[mask]
    # print(ms_target)
    ## zone1 points
    for mi, r_l, r_r in zip(ms_target, r_left, r_right):
        n = max(ns[mi], 0)

        # interior anchor radii, evenly spaced strictly inside (r_l, r_r)
        xs = np.arange(1, int(n)+1)
        if n > 0:
            # interp n points between r_l and r_r
            interior_r = r_l + xs/(n+1) * (r_r - r_l)
        else:
            interior_r = np.empty(0)

        # restrict nearest-grid lookup to samples inside this zone so a
        # slightly-out-of-band grid point in the neighbouring zone can't
        # be chosen (which would leak a spurious spike from that zone).
        in_zone = (r.ravel() >= r_l) & (r.ravel() < r_r)
        zone_idx = np.flatnonzero(in_zone)
        zone_r = r.ravel()[zone_idx]
        zone_profile = profile.ravel()[zone_idx]

        def sample(rq):
            if zone_idx.size == 0:
                return 0.0  # zone has no grid samples; fall back to 0
            # clamp query into the in-zone radius range for safety
            rq_c = np.clip(rq, zone_r.min(), zone_r.max())
            local = np.argmin(np.abs(zone_r - rq_c))
            return zone_profile[local]

        ## logistic sampling function for height
        # p in (0, 1]: fraction of the zone that a single beam spans.
        # p -> 0 (wide zones)  => mag -> 0  => uniform (linear) sampling.
        # p -> 1 (beam-limited) => mag -> inf => sigmoid becomes a step,
        # collapsing all interior anchors to a single radius for an FZP-like rectangle.
        width = zone_widths[mi]
        p = min(beam_width / width, 1.0)
        mag = p / (1.0 - p + 1e-12)
        # print("Mag:", mag)

        a = (r_l-r_r)/(0.5-1/(1+np.exp(-(int(n)+1)*mag)))
        b = r_l-a/2

        sampling_r = a/(1+np.exp(-mag*xs))+b
        interior_h = np.array([sample(rq) for rq in sampling_r])

        h_l = 0 #sample(r_l)
        h_r = interior_h[-1] #sample(r_r)
        print(np.abs(r_r-sampling_r[-1]))

        zone_pts = np.column_stack([
            np.concatenate([[r_l], interior_r, [r_r]]),
            np.concatenate([[h_l], interior_h, [h_r]]),
        ])
        points.append(zone_pts)

    if len(ms_target) == 0:
        return kinoform.profile, None
    # print(points)
    profile, _ = zones.zone_quantization(kinoform, points, m=ms_target)
    return profile, None
