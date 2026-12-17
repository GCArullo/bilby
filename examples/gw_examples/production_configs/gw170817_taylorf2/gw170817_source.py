"""GW170817, low-spin TaylorF2 with the Schwarzschild ISCO termination."""

import lal
import numpy as np
from bilby.gw.source import lal_binary_neutron_star


def isco(mass_1, mass_2):
    return 1 / (6**1.5 * np.pi * lal.MTSUN_SI * (mass_1 + mass_2))


def binary_neutron_star(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1,
                        phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, lambda_1, lambda_2, **kwargs):
    """Keep the template endpoint mass dependent even with an explicit f_max."""
    kwargs["maximum_frequency"] = min(isco(mass_1, mass_2), kwargs["maximum_frequency"])
    return lal_binary_neutron_star(
        frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2,
        tilt_2, phi_jl, theta_jn, phase, lambda_1, lambda_2, **kwargs
    )
