"""Focused frequency-domain TaylorF2 interpolation for GW170817."""

from typing import NamedTuple

import numpy as np
from numpy.polynomial.chebyshev import chebvander

from ..conversion import chirp_mass_and_mass_ratio_to_component_masses, component_masses_to_chirp_mass
from ..detector.calibration import Recalibrate
from ..source import binary_neutron_star_frequency_sequence, lal_binary_neutron_star, schwarzschild_isco_frequency
from ..waveform_generator import LALCBCWaveformGenerator, WaveformGenerator


_ORDER = 24


class _NodeWaveform(NamedTuple):
    polarizations: dict
    stop: int


def _interpolation_grid(f):
    # Bounds on the waveform-ratio phase slope (rad/Hz) over the focused prior,
    # including arrival-time shifts. Keep the phase excursion below 16 rad.
    df = f[1] - f[0]
    x = -np.cos(np.pi * (np.arange(_ORDER) + 0.5) / _ORDER)
    inverse = np.linalg.inv(chebvander(x, _ORDER - 1))
    edges, nodes, basis = [0], [], []
    while edges[-1] < len(f):
        lo = edges[-1]
        slope = np.interp(f[lo], [23, 40, 80, 150, 250, 600, 930, 1060, 1160, 1260, 1360, 1500, 1610],
                          [7.1, 3.4, 1.4, 0.7, 0.46, 1., 1.45, 1.2, 0.91, 0.74, 0.61, 0.46, 0.36])
        size = min(int(16 / (df * slope)), len(f) - lo)
        edges.append(lo + size)
        nodes.append(f[lo] + ((x + 1) * size - 1) * df / 2)
        u = (2 * np.arange(size) + 1) / size - 1
        basis.append(np.dot(chebvander(u, _ORDER - 1), inverse))
    return np.array(edges), np.concatenate(nodes), basis


def _sequence(f, parameters):
    args = parameters.copy()
    for key in ("minimum_frequency", "maximum_frequency", "terminate_at_isco"):
        args.pop(key)
    return binary_neutron_star_frequency_sequence(None, frequencies=f, **args)


class HeterodynedTaylorF2:
    """Precompute the carrier and noise weights for fixed strain, PSDs and masks."""

    time = 1187008882.43
    ra, dec = 3.446158789437238, -0.408083882711256

    def __init__(self, likelihood, hyperbolic):
        wg = likelihood.waveform_generator
        w = wg.waveform_arguments
        settings = dict(waveform_approximant="TaylorF2", pn_amplitude_order=0, pn_phase_order=7,
                        pn_spin_order=7, pn_tidal_order=12, reference_frequency=100,
                        minimum_frequency=23, maximum_frequency=2048, terminate_at_isco=True)
        if (type(wg) not in (WaveformGenerator, LALCBCWaveformGenerator) or
                wg.frequency_domain_source_model is not lal_binary_neutron_star or
                wg.duration != 128 or wg.sampling_frequency != 4096 or
                any(w.get(key) != value for key, value in settings.items()) or
                w.get("mode_array") is not None or
                set(w) - settings.keys() - {"mode_array", "catch_waveform_errors"}):
            raise ValueError("heterodyne=True requires the focused GW170817 TaylorF2 waveform settings")
        if ((hyperbolic is not None and hyperbolic.joint) or likelihood.time_marginalization or likelihood.phase_marginalization or
                likelihood.calibration_marginalization):
            raise ValueError("Heterodyned hyperbolic inference requires independent detectors and explicit extrinsics")
        self.waveform_generator = wg
        # The largest ISCO in the validated mass box is below 1610 Hz.
        first = np.searchsorted(wg.frequency_array, 23)
        self.f = wg.frequency_array[first:np.searchsorted(wg.frequency_array, 1610, side="right")]
        self.edges, self.nodes, self.basis = _interpolation_grid(self.f)
        m1, m2 = chirp_mass_and_mass_ratio_to_component_masses(1.1975, 0.85)
        ref = dict(w, mass_1=m1, mass_2=m2, luminosity_distance=40., theta_jn=0., phase=0.,
                   a_1=0., a_2=0., tilt_1=0., tilt_2=0., phi_12=0., phi_jl=0., lambda_1=300., lambda_2=300.)
        carrier = _sequence(self.f, ref)["plus"]
        node_carrier = _sequence(self.nodes, ref)["plus"]
        self.detectors = {}
        for ifo in likelihood.interferometers:
            if type(ifo.calibration_model) is not Recalibrate:
                raise ValueError("Heterodyned GW170817 waveforms require fixed calibration")
            indices = np.flatnonzero(ifo.frequency_mask)
            scale2 = ifo.power_spectral_density_array[indices] * wg.duration / 4
            if not np.all(np.isfinite(scale2) & (scale2 > 0)):
                raise ValueError(f"Invalid in-band PSD for {ifo.name}")
            inv_scale = 1 / np.sqrt(scale2)
            log_scale = np.log(scale2)
            f_active = ifo.frequency_array[indices]
            bands = []
            if hyperbolic is not None and ifo.name in hyperbolic._detector_names:
                for mask in hyperbolic._get_frequency_band_masks(f_active, ifo.name):
                    selected = np.flatnonzero(mask)
                    band = slice(selected[0], selected[-1] + 1) if selected.size else slice(0, 0)
                    bands.append((band, log_scale[band].sum()))
            dt = (self.time - ifo.start_time) + ifo.time_delay_from_geocenter(self.ra, self.dec, self.time)
            overlap = (indices >= first) & (indices < first + len(self.f))
            target = np.flatnonzero(overlap)
            source = indices[target] - first
            data = ifo.frequency_domain_strain[indices] * inv_scale
            if not np.all(np.isfinite(data)):
                raise ValueError(f"Invalid in-band strain for {ifo.name}")
            self.detectors[ifo.name] = dict(
                indices=indices, inv_scale=inv_scale, data=data,
                noise_power=data.real ** 2 + data.imag ** 2,
                gaussian_normalization=-log_scale.sum() - len(data) * np.log(2 * np.pi),
                bands=bands, target=target, source=source,
                carrier=carrier[source] * np.exp(-2j * np.pi * self.f[source] * dt) * inv_scale[target],
                node_carrier=node_carrier * np.exp(-2j * np.pi * self.nodes * dt),
            )

    def waveform(self, p):
        wg = self.waveform_generator
        # Check the physical masses and spins actually sent to LAL, including
        # proposals expressed in component masses or derived posterior columns.
        src = wg._format_parameters(p)
        m1, m2 = src["mass_1"], src["mass_2"]
        if not (m1 > 0 and m2 > 0):
            return wg.frequency_domain_strain(p)
        mc = component_masses_to_chirp_mass(m1, m2)
        aligned = all(src[f"a_{i}"] == 0 or src[f"tilt_{i}"] in (0, np.pi) for i in (1, 2))
        if not (p["ra"] == self.ra and p["dec"] == self.dec and abs(p["geocent_time"] - self.time) <= 0.020001
                and 1.1968 - 1e-12 <= mc <= 1.1988 + 1e-12 and 0.125 - 1e-12 <= m2 / m1 <= 1
                and aligned and max(abs(src["a_1"]), abs(src["a_2"])) <= 0.05
                and all(0 <= src[k] <= 5000 for k in ("lambda_1", "lambda_2"))):
            return wg.frequency_domain_strain(p)
        cutoff = schwarzschild_isco_frequency(m1, m2)
        if cutoff > self.f[-1] or cutoff < self.f[0]:
            return wg.frequency_domain_strain(p)
        stop = np.searchsorted(self.f, cutoff, side="right")
        blocks = np.searchsorted(self.edges, stop)
        nodes = self.nodes[:blocks * _ORDER]
        pols = _sequence(nodes, src)
        return None if pols is None else _NodeWaveform(pols, stop)

    def quadratic_forms(self, ifo, waveform, parameters):
        c = self.detectors[ifo.name]
        if waveform is None:
            return c["noise_power"]
        if isinstance(waveform, _NodeWaveform):
            pols, stop = waveform
            n = len(pols["plus"])
            ratio = ifo.get_detector_response(pols, parameters, frequencies=self.nodes[:n]) / c["node_carrier"][:n]
            # Real matrices apply the same Chebyshev interpolation to both quadratures.
            blocks = np.ascontiguousarray(ratio).view(float).reshape(-1, _ORDER, 2)
            dense = np.concatenate([np.dot(b, r) for b, r in zip(self.basis, blocks)]).view(complex).ravel()
            count = np.searchsorted(c["source"], stop)
            residual = c["data"].copy()
            residual[c["target"][:count]] -= c["carrier"][:count] * dense[c["source"][:count]]
        else:
            h = ifo.get_detector_response(waveform, parameters)
            residual = c["data"] - h[c["indices"]] * c["inv_scale"]
        return residual.real ** 2 + residual.imag ** 2
