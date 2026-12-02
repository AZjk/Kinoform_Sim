"""Shared pytest setup: draw figures off-screen and provide the parameters some checks take."""
import matplotlib

matplotlib.use("Agg")

import pytest

from kinoform_sim.optics import AngularSpectrum


@pytest.fixture
def width():
    """Slit width / aperture diameter for the diffraction checks [m]."""
    return 0.5e-2


@pytest.fixture
def height():
    """Slit height for the diffraction checks [m]."""
    return 0.5e-2


@pytest.fixture
def propagation_func():
    """Propagator class the free-space checks run with."""
    return AngularSpectrum
