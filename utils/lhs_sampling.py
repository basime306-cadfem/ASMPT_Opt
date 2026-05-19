import numpy as np
from scipy.stats import qmc


def lhs_samples(n: int,
                d_min: float, d_max: float,
                o_min: float, o_max: float,
                w_min: float, w_max: float) -> np.ndarray:
    """
    Returns an (n, 3) array of Latin-Hypercube samples:
        col-0 = hole_diameter_mm
        col-1 = hole_offset_mm
        col-2 = width_mm  (plate width / half-width increment)
    """
    sampler      = qmc.LatinHypercube(d=3, scramble=True, seed=42)
    unit_samples = sampler.random(n=n)

    l_bounds = [d_min, o_min, w_min]
    u_bounds = [d_max, o_max, w_max]

    return qmc.scale(unit_samples, l_bounds, u_bounds)
