"""Refractive lenses: visible-light biconvex lens and X-ray parabolic lens."""
import numpy as np

from ..base import SimulationObject
from .base import CircularLens, XrayLens


class OpticalLens(CircularLens):
    def __init__(self, R, n, t0, R1, R2, simulation: SimulationObject, z, **kwargs):
        self.t0 = t0
        self.R1 = R1
        self.R2 = R2
        assert (R1 != R2)
        self.f = 1/((n-1)*(1/R1-1/R2))
        # print(self.f)
        super().__init__(self.f, R, n, simulation, z,**kwargs)
        
    def thickness(self, *args, **kwargs):
        X = args[0]
        r_squared = X**2
        if self.simulation.dim == 2:
            Y = args[1]
            r_squared += Y**2
        
        t_parabolic = self.t0-r_squared/2*(1/self.R1 - 1/self.R2)
    
        return t_parabolic


class XrayParabolicLens(XrayLens):
    def __init__(self, f, R, n, simulation: SimulationObject, z, **kwargs):
        self.delta = (1.-n).real
        super().__init__(f, R, n, simulation, z,**kwargs)
        
    def copy(self, dim=None):
        return XrayParabolicLens(self.f, self.R_orig, self.n, self.simulation.copy(dim=dim), self.z, **self.kwargs)
        
    def thickness(self, *args, **kwargs):
        X = args[0]
        r_squared = X**2
        if self.simulation.dim == 2:
            Y = args[1]
            r_squared += Y**2
        # Elements of modern x-ray physics (2001)
        t_parabolic = (np.sqrt(r_squared+self.f**2)-self.f)/self.delta
    
        return t_parabolic
