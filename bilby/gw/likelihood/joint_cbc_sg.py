"""Gaussian likelihood for a CBC and one coherent, shared-sky sine-Gaussian."""

import numpy as np
from scipy.special import i0e, roots_legendre

from bilby.core.prior import Uniform, LogUniform, DeltaFunction
from bilby.core.utils import random
from bilby.core.utils.parallel import sampling_convenience_dump as context
from bilby.gw import conversion as conv
from bilby.gw.prior import UniformSourceFrame
from bilby.gw.source import cbc_plus_sine_gaussians
from .base import GravitationalWaveTransient

D, H, P = "luminosity_distance", "sine_gaussian_0_hrss", "sine_gaussian_0_phase_offset"
D0, H0 = 1000.0, 1.0e-23
REF = {D: D0, H: H0, P: 0.0}


def angles(t, u, v):
    """Log likelihood ratio averaged over the SG phase, at fixed scale factors."""
    A, C2, S2, z, b = t
    r = z - u * b
    x = v * abs(r)
    return u * A - (C2 * u * u + S2 * v * v) / 2 + x + np.log(i0e(x))


def edges(prior, panels):
    grid = np.linspace if prior.minimum == 0 else np.geomspace
    return grid(prior.minimum, prior.maximum, panels + 1)


def rule(prior, order, linear=False):
    # Uniform h gets equal-width panels even in a subinterval away from zero.
    t, w = roots_legendre(order)
    e = edges(prior, 24)
    if linear:
        e = np.linspace(prior.minimum, prior.maximum, 25)
    half = np.diff(e)[:, None] / 2
    x = (e[:-1, None] + half * (1 + t)).ravel()
    weight = (half * w).ravel() * prior.prob(x)
    return x, np.log(weight)


class JointCBCSGTransient(GravitationalWaveTransient):
    """Average over SG phase alone or jointly with distance and SG amplitude.

    Requires detector-frame parameters and independent physical priors on
    luminosity distance, hrss and SG phase. Use generate_joint_parameters
    for posterior conversion. Native CBC phase marginalization must be off.
    sg_order is the Gauss-Legendre order on each of 24 panels per axis.
    """

    def __init__(
        self,
        interferometers,
        waveform_generator,
        priors,
        reference_frame="sky",
        time_reference="geocenter",
        time_marginalization=False,
        phase_marginalization=False,
        distance_marginalization=False,
        calibration_marginalization=False,
        distance_marginalization_lookup_table=None,
        calibration_lookup_table=None,
        sg_mode="joint",
        sg_order=16,
    ):
        if (
            any(
                (
                    time_marginalization,
                    phase_marginalization,
                    distance_marginalization,
                    calibration_marginalization,
                )
            )
            or distance_marginalization_lookup_table is not None
            or calibration_lookup_table is not None
        ):
            raise ValueError("Disable native marginalizations and lookup tables")
        if sg_mode not in ("joint", "sg_phase") or int(sg_order) != sg_order or sg_order < 2:
            raise ValueError("Invalid mode or order")
        if waveform_generator.frequency_domain_source_model is not cbc_plus_sine_gaussians:
            raise ValueError("Expected cbc_plus_sine_gaussians")
        sg = {k for k in priors if "sine_gaussian" in k}
        expected = {
            "sine_gaussian_0_" + k
            for k in ("hrss", "phase_offset", "Q", "time_offset", "frequency")
        }
        if sg != expected or any(
            k in priors
            for k in (
                "redshift",
                "comoving_distance",
                "mass_1_source",
                "mass_2_source",
                "chirp_mass_source",
                "total_mass_source",
            )
        ):
            raise ValueError("Need one coherent SG and detector-frame masses")
        dp, hp, ph = (priors[k] for k in (D, H, P))
        if (
            type(dp) not in (Uniform, UniformSourceFrame)
            or dp.minimum <= 0
            or type(hp) not in (Uniform, LogUniform)
            or hp.minimum < 0
            or (type(hp) is LogUniform and hp.minimum <= 0)
            or type(ph) is not Uniform
            or not np.allclose([ph.minimum, ph.maximum], [-np.pi, np.pi], rtol=0, atol=1.0e-12)
        ):
            raise ValueError("Unsupported physical prior")
        super().__init__(
            interferometers=interferometers,
            waveform_generator=waveform_generator,
            priors=priors,
            reference_frame=reference_frame,
            time_reference=time_reference,
            jitter_time=False,
        )
        self.sg_mode, self.sg_order = sg_mode, int(sg_order)
        keys = (D, H, P) if sg_mode == "joint" else (P,)
        self._marginalized_parameters.extend(keys)
        for k in keys:
            priors[k] = DeltaFunction(peak=REF[k], name=k)
        if sg_mode == "joint":
            d, self.ld = rule(dp, self.sg_order)
            h, self.lh = rule(hp, self.sg_order, linear=type(hp) is Uniform)
            self.u, self.v = D0 / d, h / H0

    @property
    def meta_data(self):
        return dict(
            super().meta_data,
            sg_mode=self.sg_mode,
            sg_order=self.sg_order,
            sg_panels=24,
            sg_reference=REF.copy(),
            sg_integrated=list(self.marginalized_parameters),
        )

    def stats(self, parameters):
        """Return network (d|C), (C|C), (S|S), <d,S> and <C,S> at REF.

        The last two products must remain complex until after summation.
        The SG amplitude is independent of the CBC distance.
        """
        p = dict(parameters)
        for key in (
            "sine_gaussian_parameters",
            "independent_sine_gaussian_parameters",
            "incoherent_sine_gaussian_parameters",
        ):
            p.pop(key, None)
        p.update(REF)
        p.update(self.get_sky_frame_parameters(p))
        wave = self.waveform_generator.frequency_domain_strain(p)
        if wave is None:
            return None
        cbc = wave.component_polarizations["cbc"]
        A = C2 = S2 = 0.0
        z = b = 0j
        for ifo in self.interferometers:
            C = self._compute_full_waveform(cbc, ifo, p)
            S = self._compute_full_waveform(wave, ifo, p) - C
            A += ifo.inner_product(C).real
            C2 += ifo.optimal_snr_squared(C).real
            S2 += ifo.optimal_snr_squared(S).real
            z += np.conj(ifo.inner_product(S))
            b += ifo.template_template_inner_product(C, S)
        if not np.all(np.isfinite([A, C2, S2, z, b])):
            raise FloatingPointError("Nonfinite products")
        return A, C2, S2, z, b

    def log_likelihood_ratio(self, parameters):
        t = self.stats(parameters)
        if t is None:
            return np.nan_to_num(-np.inf)
        if self.sg_mode == "sg_phase":
            return float(angles(t, D0 / parameters[D], parameters[H] / H0))
        return self._integrate(t)

    def _integrate(self, t):
        A, C2, S2, z, b = t
        u, v = self.u, self.v
        x = np.abs(z - u * b)[:, None] * v
        upper = (u * A - 0.5 * C2 * u**2 + self.ld)[:, None] + (self.lh - 0.5 * S2 * v**2) + x
        # Each weighted term is exp(upper) * i0e(x), with 0 < i0e(x) <= 1.
        # Evaluate the Bessel function only where the omitted sum could
        # exceed machine precision times the one known term at the peak.
        peak = upper.argmax()
        scale = upper.flat[peak]
        cutoff = scale + np.log(np.finfo(float).eps * i0e(x.flat[peak]) / upper.size)
        keep = upper >= cutoff
        return float(scale + np.log(np.sum(np.exp(upper[keep] - scale) * i0e(x[keep]))))

    def generate_posterior_sample_from_marginalized_likelihood(self, parameters):
        p = dict(parameters)
        t = self.stats(p)
        if t is None:
            raise ValueError("Invalid posterior waveform")
        if self.sg_mode == "joint":
            p[D], p[H] = draw_pair(t, self.priors[D], self.priors[H], random.rng)
        r = t[3] - (D0 / p[D]) * t[4]
        p[P] = random.rng.vonmises(-np.angle(r), (p[H] / H0) * abs(r))
        return p


def draw_pair(t, dp, hp, rng):
    """Draw continuous physical parameters, independently of quadrature nodes."""
    # The log phase integral is separately convex in u and v. Bound it
    # by corner interpolation and add the largest quadratic chord errors.
    d, h = edges(dp, 160), edges(hp, 160)
    u, v = D0 / d, h / H0
    f = angles(t, u[:, None], v[None, :])
    top = np.maximum.reduce([f[:-1, :-1], f[:-1, 1:], f[1:, :-1], f[1:, 1:]])
    top += (t[1] * np.diff(u)[:, None] ** 2 + t[2] * np.diff(v)[None, :] ** 2) / 8
    # Uniform or piecewise-linear distance density. Include interior knots.
    m = dp.prob(d)
    m = np.maximum(m[:-1], m[1:])
    if type(dp) is UniformSourceFrame:
        idx = np.clip(np.searchsorted(d, dp.xx) - 1, 0, len(m) - 1)
        np.maximum.at(m, idx, dp.prob(dp.xx))
    # Uniform or decreasing log-uniform amplitude density.
    cap = top + np.log(m[:, None]) + np.log(hp.prob(h[:-1])[None, :]) + 1.0e-9
    logw = cap + np.log(np.diff(d)[:, None]) + np.log(np.diff(h)[None, :])
    cdf = np.cumsum(np.exp(logw.ravel() - logw.max()))
    cdf /= cdf[-1]
    for _ in range(1024):
        k = np.searchsorted(cdf, rng.random(64), side="right")
        i, j = np.unravel_index(k, top.shape)
        a = rng.uniform(d[i], d[i + 1])
        q = rng.uniform(h[j], h[j + 1])
        loga = angles(t, D0 / a, q / H0) + np.log(dp.prob(a)) + np.log(hp.prob(q)) - cap[i, j]
        if np.any(loga > 0) or not np.isfinite(loga).all():
            raise ArithmeticError("Invalid rejection bound or density")
        ok = np.flatnonzero(np.log(rng.random(len(k))) < loga)
        if len(ok):
            return a[ok[0]], q[ok[0]]
    raise RuntimeError("Refine reconstruction grid and retry conversion")


def generate_joint_parameters(sample, likelihood=None, priors=None, npool=1, pool=None):
    """Reconstruct before standard SG conversion, keeping reduced log densities."""
    if not isinstance(likelihood, JointCBCSGTransient):
        raise TypeError("Joint likelihood required")
    if isinstance(sample, dict):
        # No conditional redraw of injection truth.
        return conv.generate_all_cbc_plus_sine_gaussian_parameters(
            sample.copy(), likelihood=None, priors=None
        )
    rows = sample.copy().reset_index(drop=True)
    old = context.likelihood
    try:
        # The serial fill_sample path reads this process-local binding.
        context.likelihood = likelihood
        rows = conv.generate_posterior_samples_from_marginalized_likelihood(
            rows, likelihood=likelihood, npool=npool, pool=pool, use_cache=False
        )
        if priors is None:
            priors = likelihood.priors.copy()
        for k in likelihood.marginalized_parameters:
            priors[k] = likelihood.priors[k]
        explicit = GravitationalWaveTransient(
            interferometers=likelihood.interferometers,
            waveform_generator=likelihood.waveform_generator,
            priors=priors,
            reference_frame=likelihood._reference_frame_str,
            time_reference=likelihood.time_reference,
            jitter_time=False,
        )
        return conv.generate_all_cbc_plus_sine_gaussian_parameters(
            rows, likelihood=explicit, priors=priors, npool=1, pool=None
        )
    finally:
        context.likelihood = old
