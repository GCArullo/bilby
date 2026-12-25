"""Focused TaylorF2 interpolation for the targeted GW170817 configurations."""

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.fft import irfft, rfft
from scipy.linalg import cho_solve, solve_triangular
from scipy.signal import CZT

from bilby.gw.detector.calibration import Recalibrate
from bilby.gw.likelihood import WindowedTimeDomainGravitationalWaveTransient
from bilby.gw.likelihood.time_domain import _GohbergSemenculToeplitzInverse
from bilby.gw.source import binary_neutron_star_frequency_sequence, sinegaussian
from gw170817_source import GLITCH_GPS, binary_neutron_star, binary_neutron_star_sg, isco


# Interpolate the complex response divided by a nearby, non-vanishing carrier.
# Bin widths control the phase change of this ratio, not of the original chirp.
ORDER = 24
TIME = 1187008882.43
RA, DEC = 3.446158789437238, -0.408083882711256


def _nodes(f):
    x = -np.cos(np.pi * (np.arange(ORDER) + 0.5) / ORDER)
    inverse = np.linalg.inv(chebvander(x, ORDER - 1))
    edges = [0]
    nodes, basis = [], []
    while edges[-1] < len(f) and f[edges[-1]] < 1610:
        lo = edges[-1]
        # Conservative phase-gradient estimates (rad/Hz) for the targeted
        # box, including tides, +/-20 ms arrival shifts and the ISCO cut.
        slope = np.interp(f[lo],
                          [23, 40, 80, 150, 250, 600, 930, 1060, 1160, 1260, 1360, 1500, 1610],
                          [7.1, 3.4, 1.4, 0.7, 0.46, 1., 1.45, 1.2, 0.91, 0.74, 0.61, 0.46, 0.36])
        width = 16 / slope
        hi = min(lo + int(width * 128), len(f))
        edges.append(hi)
        u = (2 * np.arange(hi - lo) + 1) / (hi - lo) - 1
        nodes.append(f[lo] + ((x + 1) * (hi - lo) - 1) / 256)
        basis.append(np.dot(chebvander(u, ORDER - 1), inverse))
    return np.array(edges), np.concatenate(nodes), basis


def _sequence(f, p):
    # The arbitrary-frequency LAL call has no uniform-grid cutoffs.
    args = {key: value for key, value in p.items() if key not in ("minimum_frequency", "maximum_frequency")}
    return binary_neutron_star_frequency_sequence(None, frequencies=f, **args)


class WindowedTaylorF2(WindowedTimeDomainGravitationalWaveTransient):
    """Use frequency summaries for the Gaussian part and reconstruct the L1 window."""

    def _build_detector_likelihood_caches(self):
        cache = super()._build_detector_likelihood_caches()
        wg = self.waveform_generator
        w = wg.waveform_arguments
        self._with_sg = wg.frequency_domain_source_model is binary_neutron_star_sg
        if self._with_sg and (self.window_mode != "gaussian" or self.sigma != 1 or self.noise_parameter_keys):
            raise ValueError("Use a stationary Gaussian for the explicit L1 burst runs")
        if (any(type(ifo.calibration_model) is not Recalibrate for ifo in self.interferometers) or
                wg.frequency_domain_source_model not in (binary_neutron_star, binary_neutron_star_sg) or
                w["waveform_approximant"] != "TaylorF2" or w["pn_amplitude_order"] != 0 or
                (w["pn_phase_order"], w["pn_spin_order"], w["pn_tidal_order"]) != (7, 7, 12) or
                w["reference_frequency"] != 100 or w.get("mode_array") is not None or
                wg.duration != 128 or wg.sampling_frequency != 4096 or
                w["minimum_frequency"] != 23 or w["maximum_frequency"] != 2048 or
                set(self.time_window) != {"L1"}):
            raise ValueError("Use the full windowed likelihood outside the supplied TaylorF2 setup")
        n = cache["L1"].size
        win = cache["L1"].window
        t = np.arange(win.start, win.stop) - n
        self._band = slice(23 * 128, n // 2)
        for ifo in self.interferometers:
            if not np.all(ifo.frequency_mask[self._band]):
                raise ValueError("Use the full windowed likelihood for a notched band")
        self._f = wg.frequency_array[self._band]
        self._edges, self._nodes, self._basis = _nodes(self._f)
        # Face-on plus polarisation at Mc=1.1975, q=0.85. Extend through
        # 2048 Hz to cover every possible ISCO without dividing by zero.
        m1 = 1.1975 * 1.85**0.2 / 0.85**0.6
        ref = dict(w, mass_1=m1, mass_2=m1 * 0.85, luminosity_distance=40.,
                   theta_jn=0., phase=0., a_1=0., a_2=0., tilt_1=0., tilt_2=0.,
                   phi_12=0., phi_jl=0., lambda_1=300., lambda_2=300.)
        carrier = _sequence(self._f, ref)["plus"] * wg.sampling_frequency
        node_carrier = _sequence(self._nodes, ref)["plus"]
        self._summary = {}
        self._background = 0.
        for ifo in self.interferometers:
            c = cache[ifo.name]
            dt = (TIME - ifo.start_time) + ifo.time_delay_from_geocenter(RA, DEC, TIME)
            h0 = carrier * np.exp(-2j * np.pi * self._f * dt)
            h0_nodes = node_carrier * np.exp(-2j * np.pi * self._nodes * dt)
            if c.conditional:
                # Raw data throughout. The frequency weights apply J = C^-1.
                precision = c.precision[self._band]
                spectrum = rfft(c.data) * c.precision
                weighted = irfft(spectrum, n=n)
                self._background += c.log_normalisation - 0.5 * np.dot(c.data, weighted)
                cross = (2 / n) * spectrum[self._band].conj() * h0
                if ifo.name == "L1":
                    self._gap_data = weighted[win].copy()
                    # Solve the large, fixed glitch contribution once. Only the
                    # waveform quadratic needs the FFT inverse at each proposal.
                    self._gap_solution = cho_solve((c.hole_factor, True), self._gap_data)
                    self._gap_power = np.dot(self._gap_data, self._gap_solution)
                    # Normalise the Toeplitz block to a unit diagonal before
                    # building its Gohberg-Semencul generator in strain units.
                    column = c.hole_factor[:, 0] * c.hole_factor[0, 0]
                    self._gap_scale = column[0]
                    unit = np.zeros(len(column))
                    unit[0] = self._gap_scale
                    first = cho_solve((c.hole_factor, True), unit)
                    self._gap_inverse = _GohbergSemenculToeplitzInverse.from_acf_and_generator(
                        column / self._gap_scale, first
                    )
            else:
                b = c.whitener[self._band]
                precision = b**2
                z = c.data.copy()
                if self._with_sg:
                    self._background += c.log_normalisation - 0.5 * np.dot(z, z)
                    self._background -= 0.5 * len(z[c.window]) * np.log(2 * np.pi)
                else:
                    if c.hole_factor is None:
                        z[c.window] = 0.
                    self._background += c.gaussian_background(c.data)
                cross = (2 / n) * rfft(z)[self._band].conj() * b * h0
            power = (2 / n) * np.cumsum(precision * abs(h0)**2)
            linear = np.concatenate([np.dot(cross[start:stop], mat) for start, stop, mat in self._bins()])
            self._summary[ifo.name] = h0_nodes, linear, power, cross
            if ifo.name == "L1":
                if self._with_sg:
                    self._prepare_sg(c, h0 * b, GLITCH_GPS - ifo.start_time)
                    continue
                # Raw conditional and inpainting modes both need (J h)_gap.
                factor = precision if c.hole_factor is not None else b
                self._local = (2 / n) * h0 * factor

        if self._with_sg:
            return cache

        # A chirp-z transform evaluates just the marked inverse-DFT samples.
        self._transforms, self._rotations = [], []
        projected = []
        for lo, hi, mat in self._bins():
            transform = CZT(hi - lo, len(t), w=np.exp(2j * np.pi / n), a=np.exp(-2j * np.pi * t[0] / n))
            rotation = np.exp(2j * np.pi * (((lo + self._band.start) * t) % n) / n)
            self._transforms.append(transform)
            self._rotations.append(rotation)
            block = transform(mat.T * self._local[lo:hi]) * rotation
            projected.append(block)
        self._projected = np.concatenate(projected)
        return cache

    def _gap_quadratic(self, v):
        return self._gap_inverse.quadratic_form(v) / self._gap_scale

    def _bins(self):
        return zip(self._edges[:-1], self._edges[1:], self._basis)

    def log_likelihood(self, parameters):
        p = self._resolve_signal_likelihood_parameters(parameters)
        if not self._validate_active_noise_parameters(p):
            return -np.inf
        if (p["ra"] != RA or p["dec"] != DEC or abs(p["geocent_time"] - TIME) > 0.020001 or
                not 1.1968 <= p["chirp_mass"] <= 1.1988 or not 0.125 <= p["mass_ratio"] <= 1 or
                max(abs(p["chi_1"]), abs(p["chi_2"])) > 0.05 or
                not all(0 <= p[k] <= 5000 for k in ("lambda_1", "lambda_2"))):
            return super().log_likelihood(parameters)

        src = self.waveform_generator._format_parameters(p)
        if self._with_sg:
            bursts = src.pop("incoherent_sine_gaussian_parameters", {}).get("L1", [])
            if not bursts or any(abs(s["time_offset"]) > 1 or s["Q"] / s["frequency"] > 1.2 for s in bursts):
                return super().log_likelihood(parameters)
            for key in ("geocent_time", "ra", "dec"):
                src.pop(key)
        end = np.searchsorted(self._f, isco(src["mass_1"], src["mass_2"]), side="right")
        if not 0 < end <= self._edges[-1]:
            return super().log_likelihood(parameters)
        last = np.searchsorted(self._edges, end, side="left") - 1
        full = last * ORDER
        lo, hi = self._edges[last:last + 2]
        freq = self._nodes[:full + ORDER]
        polarizations = _sequence(freq, src)
        if polarizations is None:
            return -np.inf

        logl = self._background
        for ifo in self.interferometers:
            h0, linear, power, cross = self._summary[ifo.name]
            ratio = ifo.get_detector_response(polarizations, p, frequencies=freq) / h0[:len(freq)]
            # Integrate only up to ISCO within the final bin. Restricted
            # TaylorF2 has frequency-independent |h/h0|, so its norm is exact.
            tail = np.dot(self._basis[last][:end - lo], ratio[full:])
            logl += (np.dot(linear[:full], ratio[:full]) + np.dot(cross[lo:end], tail)).real
            logl -= 0.5 * abs(ratio[0])**2 * power[end - 1]
            if ifo.name != "L1":
                continue
            if self._with_sg:
                logl += self._sg_correction(bursts, ratio, last, tail)
                continue
            partial = np.zeros(hi - lo, complex)
            partial[:end - lo] = self._local[lo:end] * tail
            z = (np.dot(ratio[:full], self._projected[:full]) +
                 self._rotations[last] * self._transforms[last](partial)).real
            c = self._detector_likelihood_caches[ifo.name]
            if c.conditional:
                # r.T J r - q is the Gaussian exterior quadratic. The conditional
                # determinant cancels its gap determinant, already accounted for above.
                q = self._gap_power - 2 * np.dot(self._gap_solution, z) + self._gap_quadratic(z)
                if q <= 1e-8 * self._gap_power:
                    v = self._gap_data - z
                    q = np.dot(v, cho_solve((c.hole_factor, True), v, check_finite=False))
                logl += 0.5 * q + self._conditional_log_density(q, len(z), p)
                continue
            if c.hole_factor is not None:
                z = solve_triangular(c.hole_factor, z, lower=True, check_finite=False)
            elif self.window_mode in ("gaussian", "hyperbolic"):
                logl += self._window_log_likelihood(c.data[c.window] - z, p)
            logl += 0.5 * np.dot(z, z)
        return float(logl)

    def _prepare_sg(self, c, carrier, origin):
        """Integrate smooth burst shapes against the full-resolution data, PSD and CBC basis."""
        # Remove the fixed glitch time. At most one second of delay remains.
        # Interpolate in 2 Hz cells of 256 FFT bins, including the burst power.
        size, order = 256, 48
        x = -np.cos(np.pi * (np.arange(order) + 0.5) / order)
        u = (2 * np.arange(size) + 1) / size - 1
        basis = np.dot(chebvander(u, order - 1), np.linalg.inv(chebvander(x, order - 1)))
        f = self.waveform_generator.frequency_array
        nodes = f[:-1:size, None] + x + 1 - 0.5 / 128
        self._sg_f = np.r_[f[0], nodes.ravel(), f[-1]]
        self._sg_basis = basis
        data = rfft(c.data)
        gain = c.rate * c.whitener * np.exp(-2j * np.pi * f * origin)
        # DC and Nyquist are real and count once. Treat them separately.
        self._sg_ends = gain[[0, -1]], data[[0, -1]].real, c.size
        gain[0] = 0
        linear = (2 / c.size) * gain.conj() * data
        power = abs(gain)**2 / c.size
        self._sg_linear = np.dot(linear[:-1].reshape(-1, size), basis).ravel()
        self._sg_power = np.dot(power[:-1].reshape(-1, size), basis).ravel()
        self._sg_cross = (2 / c.size) * gain[self._band].conj() * carrier
        self._sg_blocks = []
        for lo, hi, mat in self._bins():
            first, offset = divmod(self._band.start + lo, size)
            cells = (offset + hi - lo + size - 1) // size
            block = np.zeros((cells * size, ORDER), dtype=complex)
            block[offset:offset + hi - lo] = self._sg_cross[lo:hi, None] * mat
            weights = np.dot(basis.T, block.reshape(cells, size, ORDER)).transpose(1, 0, 2)
            self._sg_blocks.append((first, offset, weights.reshape(-1, ORDER)))

    def _sg_correction(self, bursts, ratio, last, tail):
        """Add (d-h|g) - (g|g)/2 on L1 alone, including all burst cross terms."""
        g = np.zeros_like(self._sg_f, dtype=complex)
        for sg in bursts:
            # Beyond ten spectral widths the envelope is below exp(-50).
            width = 10 * sg["frequency"] / sg["Q"]
            i, j = np.searchsorted(self._sg_f, (sg["frequency"] - width, sg["frequency"] + width))
            component = sinegaussian(self._sg_f[i:j], **sg)
            g[i:j] += component["plus"] + component["cross"]
        gain, data, n = self._sg_ends
        ends = (g[[0, -1]] * gain).real
        total = np.dot(ends, data - 0.5 * ends) / n
        g = g[1:-1]
        total += np.vdot(g, self._sg_linear).real - np.dot(abs(g)**2, self._sg_power)
        # Use the full FFT grid in the CBC bin crossed by ISCO.
        order = self._sg_basis.shape[1]
        for k, (first, offset, weights) in enumerate(self._sg_blocks[:last + 1]):
            local = g[first * order:first * order + len(weights)]
            if k == last:
                dense = np.dot(local.reshape(-1, order), self._sg_basis.T).ravel()
                lo = self._edges[last]
                total -= np.vdot(dense[offset:offset + len(tail)], self._sg_cross[lo:lo + len(tail)] * tail).real
            else:
                total -= np.vdot(local, np.dot(weights, ratio[k * ORDER:(k + 1) * ORDER])).real
        return total
