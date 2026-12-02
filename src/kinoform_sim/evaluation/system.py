"""Propagate a beam through a whole optical system, object by object."""
import time

import numpy as np

from ..optics import AngularSpectrum, Propagator, SimulationObject, ThinLens, Waveform

__all__ = ["build_simulation", "rayleigh", "run", "simulation_sideview"]


def build_simulation(N, Lx, Ly=None, Lz=1000):
    return SimulationObject(Lx=Lx, Nx=N, Lz=Lz, Ly=Ly, Ny=N)


def rayleigh(wavelength, f, D):
    """Diffraction-limited resolution of an aperture of width `D` at focal length `f` [m]."""
    return wavelength * f/D


def run(simulation: SimulationObject, z):
    """Propagate the registered source to `z`, applying every registered lens and aperture on the way.

    Objects join the system by being created with ``register=True``.
    """
    print("Running simulation...")
    # verify simulation setup
    simulation.check_collisions()
    z = min(simulation.Lz, z)

    propagator : Propagator = simulation.propagator # type:ignore

    objects = simulation.objects
    source = objects["source"]
    lens = np.array(objects.get("lens", []))
    aperture = np.array(objects.get("aperture", []))
    prop_objects = np.concatenate([lens, aperture])

    locations = np.array([obj.z for obj in prop_objects])
    order = np.argsort(locations)
    prop_objects = prop_objects[order]

    locations = np.concatenate([[source.z], locations[order]])

    mask = locations <= z
    locations = locations[mask]
    dzs = np.round(locations[1:] - locations[:-1], 10)
    assert len(dzs) <= len(prop_objects)

    t_s = time.time()
    for obj, dz in zip(prop_objects, dzs):
        print(f"Propagating by {dz} m")
        source.propagate(dz, propagator)
        obj.transform(source)
        print(f"    {type(obj).__name__} Reached.")

    dz = np.round(z-locations[-1], 10)
    print(f"Propagating to {z} m")
    source.propagate(dz, propagator)

    t_e = time.time()
    print(f"Finished running in {np.abs(t_e-t_s):3f} s")
    return source


def simulation_sideview(source: Waveform, lens: ThinLens, z_max, dz):
    """Step `source` through `lens` up to `z_max` and return the field in the x-z plane.

    The result has shape (Nx, Nz); for a 2-D simulation it is the y = 0 cut.
    """
    simulation = source.simulation
    propagator = AngularSpectrum(simulation=simulation)
    Nz = int(z_max//dz)
    print("Nz:", Nz)
    print("Simulating ...")

    dim = simulation.dim
    view = np.zeros((simulation.Nx, Nz), dtype=np.complex128)

    lens_reached = False
    pending_dz = 0.0
    for i in range(Nz):
        source_z = np.round(source.z, 10) # nm accuracy
        lens_z = lens.z
        if i % 10 == 0: print(f"Source at z={source_z}", flush=True)
        if not lens_reached and source_z + dz >= lens_z:
            diff = lens_z - source_z
            source.propagate(diff, propagator)
            lens.transform(source)
            lens_reached = True
            pending_dz = dz - diff
            print("Source has reached lens")
        else:
            step = pending_dz + dz if pending_dz > 0 else dz
            source.propagate(step, propagator)
            pending_dz = 0.0

        if dim == 1:
            sl = source.field
        else:
            #y = 0 slice on meshgrid
            X, _ = source.grid
            cy = X.shape[0] // 2
            sl = source.field[cy,:]
        view[:,i] = sl

    print("Simulation Complete.")
    return view
