"""Surface roughness left by etching.

Each model takes a lens and returns ``(profile, err)`` for :meth:`ThinLens.add_error`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from ..base import ThinLens
    from ..lenses import FZP, CircularLens, Kinoform

__all__ = ['periodic_etch', 'random_etch', 'gaussian_etch']


def periodic_etch(lens: ThinLens, err: float, interval: int = 1) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply a deterministic periodic thickness offset to aperture pixels.

    Every ``interval``-th pixel inside the aperture (in ravel order) receives
    an additive height perturbation of ``err``. The resulting profile is
    clamped so it does not reverse the sign of the original (i.e. a positive
    profile stays non-negative).

    Parameters
    ----------
    lens : ThinLens
        Target lens (any subclass).
    err : float
        Height perturbation applied to selected pixels [m]. May be negative.
    interval : int, optional
        Spacing between perturbed pixels (in flattened aperture index order).
        Default is 1 (every pixel).

    Returns
    -------
    profile : ndarray
        Updated profile array.
    errors : ndarray
        Array of the same shape as ``lens.profile`` containing the applied
        per-pixel error values (zero for unperturbed pixels).
    """
    errors = np.zeros_like(lens.profile)
    aperture_mask = lens.aperture_field > 0
    aperture_idx = np.flatnonzero(aperture_mask.ravel())

    # interval = len(aperture_idx)//count if count != 0 else 1
    etched_idx = aperture_idx[::interval]
    errors.flat[etched_idx] = err

    profile = lens.profile + errors

    # prevents errors from breaking plano surface
    if np.all(lens.profile >= 0): profile[profile < 0] = 0
    elif np.all(lens.profile <= 0): profile[profile > 0] = 0
    else: pass

    return profile, errors


def random_etch(lens: ThinLens, max_err: float, interval: int = 1, distribution=None, seed=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply random thickness perturbations to a random subset of aperture pixels.

    A random sample of ``len(aperture_pixels) // interval`` pixels inside the
    aperture receives an additive height error drawn from the specified
    distribution, scaled to ``max_err``. The result is clamped to preserve
    the sign of the original profile.

    Parameters
    ----------
    lens : ThinLens
        Target lens (any subclass).
    max_err : float
        Scale of the random perturbations [m]. Interpretation depends on
        ``distribution``:

        - ``None`` (default): uniform draw from ``[-max_err, max_err]``.
        - ``"gaussian"``: normal draw scaled by ``max_err``.
        - ``"cauchy"``: standard Cauchy draw scaled by ``max_err``.
        - ``"exponential"``: standard exponential draw scaled by ``max_err``.

    interval : int, optional
        Subsampling factor. Approximately ``1/interval`` of aperture pixels
        are perturbed. Default is 1 (all pixels).
    distribution : str or None, optional
        Random distribution to use (see ``max_err`` above). Default is
        ``None`` (uniform).
    seed : int or None, optional
        Seed for the random number generator (reproducibility). Default is
        ``0`` when ``None``.

    Returns
    -------
    profile : ndarray
        Updated profile array.
    errors : ndarray
        Array of the same shape as ``lens.profile`` with per-pixel error
        values (zero for unperturbed pixels).
    """
    if seed is None: seed = 0
    rng = np.random.default_rng(seed)

    errors = np.zeros_like(lens.profile)
    aperture_mask = lens.aperture_field > 0
    aperture_idx = np.flatnonzero(aperture_mask.ravel())

    match distribution:
        case "gaussian":
            random_vals = max_err*rng.normal(size=lens.profile.size)
        case "cauchy":
            random_vals = max_err*rng.standard_cauchy(size=lens.profile.size)
        case "exponential":
            random_vals = max_err*rng.standard_exponential(size=lens.profile.size)
        case _:
            random_vals = rng.uniform(low=-max_err, high=max_err, size=lens.profile.size)


    count = len(aperture_idx)//interval
    etched_idx = rng.choice(aperture_idx, size=count, replace=False)
    vals = random_vals[etched_idx]
    errors.flat[etched_idx] = vals

    profile = lens.profile + errors

    # prevents errors from breaking plano surface
    if np.all(lens.profile >= 0): profile[profile < 0] = 0
    elif np.all(lens.profile <= 0): profile[profile > 0] = 0
    else: pass
    return profile, errors


def gaussian_etch(lens: CircularLens, max_err:float, invert=False, seed=None) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply spatially Gaussian-weighted random thickness perturbations.

    Generates a random error field whose envelope is a Gaussian with
    ``sigma = lens.R / 3`` (so that 3-sigma spans the full aperture radius).
    Each pixel's error is a uniform random value in ``[-max_err, max_err]``
    multiplied by the Gaussian weight at that pixel.

    Parameters
    ----------
    lens : CircularLens
        Target circular lens (any subclass).
    max_err : float
        Maximum absolute thickness perturbation [m] before the Gaussian
        weighting is applied.
    invert : bool, optional
        If ``True``, use ``1 - G(r)`` as the envelope, concentrating errors
        near the aperture edge rather than the centre. Default is ``False``.
    seed : int or None, optional
        Seed for the random number generator. Default is ``0`` when ``None``.

    Returns
    -------
    profile : ndarray
        Updated profile array.
    errors : ndarray
        Spatially distributed error field of the same shape as
        ``lens.profile``.
    """

    if seed is None: seed = 0
    rng = np.random.default_rng(seed)

    ## 3 sigma within aperture
    sigma = lens.R/3
    if lens.dim == 1:
        x = lens.grid
        r_squared = x**2
    else:
        X, Y = lens.grid
        r_squared = X**2+Y**2

    distribution = np.exp(-r_squared/(2*sigma**2))
    if invert: distribution = 1.-distribution
    err = rng.uniform(low=-max_err, high=max_err, size=np.shape(lens.profile))
    errors = distribution*err

    profile = lens.profile + errors
    if np.all(lens.profile >= 0): profile[profile < 0] = 0
    elif np.all(lens.profile <= 0): profile[profile > 0] = 0
    else: pass
    return profile, errors
