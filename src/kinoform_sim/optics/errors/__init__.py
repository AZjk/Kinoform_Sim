"""Fabrication error models for diffractive lenses.

Use them through :meth:`ThinLens.add_error`, either directly (``lens.add_error(random_etch, max_err=5e-9)``),
through the :class:`LensErrors` namespace, or by name from :data:`ERROR_MODELS` (used by study configs).
"""
from .height import cap_height, cap_floor
from .roughness import periodic_etch, random_etch, gaussian_etch
from .zones import zone_shift, zone_removal, zone_quantization
from .fzp import FZP_sidewall_taper
from .kinoform import kinoform_sidewall_taper, kinoform_zone_shrink, kinoform_height_shrink, kinoform_zone_warping


class LensErrors:
    """Fabrication error models for diffractive lenses (:class:`Kinoform`, :class:`FZP`).

    Each static method models a distinct physical imperfection that can occur
    during lens fabrication. All methods follow the same calling convention
    expected by :meth:`~.classes.ThinLens.add_error`:

    .. code-block:: python

        profile, err = LensErrors.<method>(lens, ...)
        # or via add_error:
        err = lens.add_error(LensErrors.<method>, ...)

    Returns
    -------
    profile : ndarray
        Updated thickness profile array (same shape as ``lens.profile``).
    err : ndarray or None
        Per-element or per-zone error values, or ``None`` when not applicable.
    """

    cap_height = staticmethod(cap_height)
    cap_floor = staticmethod(cap_floor)
    periodic_etch = staticmethod(periodic_etch)
    random_etch = staticmethod(random_etch)
    gaussian_etch = staticmethod(gaussian_etch)
    zone_shift = staticmethod(zone_shift)
    zone_removal = staticmethod(zone_removal)
    zone_quantization = staticmethod(zone_quantization)
    FZP_sidewall_taper = staticmethod(FZP_sidewall_taper)
    kinoform_sidewall_taper = staticmethod(kinoform_sidewall_taper)
    kinoform_zone_shrink = staticmethod(kinoform_zone_shrink)
    kinoform_height_shrink = staticmethod(kinoform_height_shrink)
    kinoform_zone_warping = staticmethod(kinoform_zone_warping)


#: name -> error model, for selecting a model from a config file
ERROR_MODELS = {
    "cap_height": cap_height,
    "cap_floor": cap_floor,
    "periodic_etch": periodic_etch,
    "random_etch": random_etch,
    "gaussian_etch": gaussian_etch,
    "zone_shift": zone_shift,
    "zone_removal": zone_removal,
    "zone_quantization": zone_quantization,
    "FZP_sidewall_taper": FZP_sidewall_taper,
    "kinoform_sidewall_taper": kinoform_sidewall_taper,
    "kinoform_zone_shrink": kinoform_zone_shrink,
    "kinoform_height_shrink": kinoform_height_shrink,
    "kinoform_zone_warping": kinoform_zone_warping,
}


def get_error(name):
    """Return the error model called `name` (case-insensitive)."""
    lookup = {key.lower(): func for key, func in ERROR_MODELS.items()}
    try:
        return lookup[name.lower()]
    except KeyError:
        raise KeyError(f"Unknown error model {name!r}; available: {sorted(ERROR_MODELS)}") from None


__all__ = ["LensErrors", "ERROR_MODELS", "get_error", *ERROR_MODELS]
