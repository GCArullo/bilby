"""Gaussian likelihood for a CBC and coherent, shared-sky sine-Gaussians."""

import numpy as np
from scipy.special import i0e, logsumexp, roots_legendre

from bilby.core.prior import Uniform, LogUniform, DeltaFunction
from bilby.core.utils import random
from bilby.core.utils.parallel import sampling_convenience_dump as context
from bilby.gw import conversion as conv
from bilby.gw.prior import UniformSourceFrame
from bilby.gw.source import cbc_plus_sine_gaussians, sinegaussian
from .base import GravitationalWaveTransient

D, H, P = "luminosity_distance", "sine_gaussian_0_hrss", "sine_gaussian_0_phase_offset"
E = "sg_epsilon"
D0 = 1000.0
H0 = conv.intrinsic_sg_hrss(1., D0)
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


def rule(prior, order, linear=False, breaks=()):
    # Uniform h gets equal-width panels even in a subinterval away from zero.
    t, w = roots_legendre(order)
    e = edges(prior, 24)
    if len(breaks):
        e = np.unique(np.r_[e, np.clip(breaks, e[0], e[-1])])
    if linear:
        e = np.linspace(prior.minimum, prior.maximum, 25)
    half = np.diff(e)[:, None] / 2
    x = (e[:-1, None] + half * (1 + t)).ravel()
    weight = (half * w).ravel() * prior.prob(x)
    return x, np.log(weight)


class JointCBCSGTransient(GravitationalWaveTransient):
    """Average over SG phase alone or jointly with distance and SG amplitude.

    Requires detector-frame parameters and independent priors on luminosity
    distance, SG amplitudes and the first SG phase. Use generate_joint_parameters
    for posterior conversion. Native CBC phase marginalization must be off.

    In joint mode, sg_partition="epsilon" or "snr" restricts the integral
    to [sg_lower, sg_upper) without renormalizing the hrss prior. Epsilon
    is the ratio of SG to CBC polarization norms in the common detector
    band. SNR is the SG network optimal SNR, including calibration.
    In epsilon mode supply a log-uniform sg_epsilon prior instead of hrss.
    Only distance and SG phase are integrated. The physical hrss follows
    from the distance, waveform shapes and sampled amplitude ratio.
    In intrinsic mode each sine_gaussian_i_intrinsic_epsilon multiplies a
    fixed SG template. All components scale as 1 / luminosity_distance.
    Integrate distance and the first SG phase, and sample the other phases.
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
        sg_partition=None,
        sg_lower=0.0,
        sg_upper=None,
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
        if (sg_mode not in ("joint", "sg_phase", "epsilon", "intrinsic")
                or int(sg_order) != sg_order or sg_order < 2):
            raise ValueError("Invalid mode or order")
        if waveform_generator.frequency_domain_source_model is not cbc_plus_sine_gaussians:
            raise ValueError("Expected cbc_plus_sine_gaussians")
        self.sg_partition = sg_partition
        self.sg_lower = float(sg_lower)
        self.sg_upper = np.inf if sg_upper is None else float(sg_upper)
        if sg_partition is not None:
            if (sg_mode != "joint" or sg_partition not in ("snr", "epsilon")
                    or not 0 <= self.sg_lower < self.sg_upper):
                raise ValueError("Invalid joint SG partition")
        elif self.sg_lower != 0 or sg_upper is not None:
            raise ValueError("Bounds require an SG partition")
        sg = {k for k in priors if "sine_gaussian" in k or k == E}
        amplitude = "intrinsic_epsilon" if sg_mode == "intrinsic" else "hrss"
        count = sum(k.endswith("_intrinsic_epsilon") for k in sg) if sg_mode == "intrinsic" else 1
        self.sg_prefixes = tuple(f"sine_gaussian_{i}_" for i in range(count))
        expected = {
            prefix + k for prefix in self.sg_prefixes
            for k in (amplitude, "phase_offset", "Q", "time_offset", "frequency")
        }
        self.amplitude_key = "sine_gaussian_0_" + amplitude
        if sg_mode == "epsilon":
            expected.remove(H)
            expected.add(E)
            self.amplitude_key = E
        if not count or sg != expected:
            raise ValueError(f"Expected complete coherent SG priors indexed from zero for sg_mode={sg_mode}")
        if sg_mode == "intrinsic" and any(priors[prefix + amplitude].minimum < 0 for prefix in self.sg_prefixes):
            raise ValueError("Intrinsic SG amplitudes must be non-negative")
        if any(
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
            raise ValueError("Need detector-frame masses and luminosity distance")
        dp, hp, ph = (priors[k] for k in (D, self.amplitude_key, P))
        if (sg_mode == "epsilon" or sg_partition) and type(hp) is not LogUniform:
            raise ValueError("Require a log-uniform amplitude prior")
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
        if sg_mode == "epsilon" or sg_partition == "epsilon":
            self.band = self.interferometers[0].frequency_mask
            if not all(np.array_equal(i.frequency_mask, self.band) for i in self.interferometers):
                raise ValueError("Epsilon requires a common detector band")
        keys = (P,) if sg_mode == "sg_phase" else (D, H, P)
        # Bilby also collects derived physical amplitudes from each draw.
        if sg_mode == "intrinsic":
            keys += tuple(prefix + "hrss" for prefix in self.sg_prefixes[1:])
        self._marginalized_parameters.extend(keys)
        for k in keys:
            if k in priors:
                priors[k] = DeltaFunction(peak=REF[k], name=k)
        if sg_mode != "sg_phase":
            d, self.ld = rule(dp, self.sg_order)
            self.u = D0 / d
        if sg_partition:
            unit = Uniform(0, 1)
            self.frac, self.lw = rule(unit, self.sg_order, linear=True)
        elif sg_mode == "joint":
            h, self.lh = rule(hp, self.sg_order, linear=type(hp) is Uniform)
            self.v = h / H0

    @property
    def meta_data(self):
        return dict(
            super().meta_data,
            sg_mode=self.sg_mode,
            sg_order=self.sg_order,
            sg_panels=24,
            sg_reference=REF.copy(),
            sg_integrated=[k for k in self.marginalized_parameters if k in self.priors],
            sg_partition=self.sg_partition,
            sg_lower=self.sg_lower,
            sg_upper=self.sg_upper if np.isfinite(self.sg_upper) else None,
        )

    def stats(self, parameters):
        """Return network products (d|C), (C|C), (S|S), <d,S>, <C,S> at REF."""
        return self._products(parameters)[0]

    def _products(self, parameters):
        """Compute network products and, where needed, the reference norm ratio.

        The last two products must remain complex until after summation.
        The two components are scaled separately after projection.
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
        if self.sg_mode == "intrinsic":
            # C contains the CBC and all SGs with sampled phases. Isolate
            # SG 0 so <C,S> includes every overlap with its unknown phase.
            first = {
                k: p.pop("sine_gaussian_0_" + k)
                for k in ("hrss", "phase_offset", "Q", "time_offset", "frequency")
            }
            p.pop(self.amplitude_key)
            sg0 = sinegaussian(self.waveform_generator.frequency_array, **first)
        wave = self.waveform_generator.frequency_domain_strain(p)
        if wave is None:
            return None, None
        cbc = wave if self.sg_mode == "intrinsic" else wave.component_polarizations["cbc"]
        ratio = 1.0 if self.sg_mode == "intrinsic" else None
        if self.sg_mode == "epsilon" or self.sg_partition == "epsilon":
            # Common frequency spacing and normalization cancel. These
            # norms precede antenna projection and detector calibration.
            c = sum(np.vdot(cbc[k][self.band], cbc[k][self.band]).real for k in ("plus", "cross"))
            s = [(wave[k] - cbc[k])[self.band] for k in ("plus", "cross")]
            ratio = np.sqrt(c / sum(np.vdot(x, x).real for x in s))
            if not np.isfinite(ratio) or ratio <= 0:
                raise FloatingPointError("Undefined CBC/SG amplitude ratio")
        A = C2 = S2 = 0.0
        z = b = 0j
        for ifo in self.interferometers:
            C = self._compute_full_waveform(cbc, ifo, p)
            if self.sg_mode == "intrinsic":
                S = self._compute_full_waveform(sg0, ifo, p)
            else:
                S = self._compute_full_waveform(wave, ifo, p) - C
            A += ifo.inner_product(C).real
            C2 += ifo.optimal_snr_squared(C).real
            S2 += ifo.optimal_snr_squared(S).real
            z += np.conj(ifo.inner_product(S))
            b += ifo.template_template_inner_product(C, S)
        if not np.all(np.isfinite([A, C2, S2, z, b])):
            raise FloatingPointError("Nonfinite products")
        return (A, C2, S2, z, b), ratio

    def _limits(self, t, ratio):
        # v = h/H0. The epsilon cut moves with distance, v = epsilon * ratio * D0/D.
        hp = self.priors[H]
        lo, hi = hp.minimum / H0, hp.maximum / H0
        if self.sg_partition == "snr":
            rho = np.sqrt(t[2])
            if rho == 0:
                return (lo, hi, ()) if self.sg_lower == 0 else (hi, hi, ())
            return max(lo, self.sg_lower / rho), min(hi, self.sg_upper / rho), ()
        a, b = self.sg_lower * ratio * D0, self.sg_upper * ratio * D0
        breaks = [x / y for x in (a, b) if 0 < x < np.inf for y in (lo, hi)]
        return (a, b, breaks) if breaks else (lo, hi, ())

    def _partial(self, t, ratio):
        hp = self.priors[H]
        lo, hi, breaks = self._limits(t, ratio)
        u, ld = self.u, self.ld
        if breaks:
            # Split the outer rule at every change of the active h bounds.
            d, ld = rule(self.priors[D], self.sg_order, breaks=breaks)
            lo = np.maximum(hp.minimum / H0, lo / d)
            hi = np.minimum(hp.maximum / H0, hi / d)
            keep = hi > lo
            u, ld = D0 / d[keep], ld[keep]
            lo, hi = lo[keep, None], hi[keep, None]
        if not np.any(hi > lo):
            # Bilby redraws infinite initial likelihoods. Keep zero-mass
            # rows in the outer prior with a finite log of numerical zero.
            return -1.e100
        width = np.log(hi / lo)
        v = lo * np.exp(width * self.frac)
        lh = self.lw + np.log(width / np.log(hp.maximum / hp.minimum))
        return self._integrate(t, u, ld, v, lh)

    def log_likelihood_ratio(self, parameters):
        t, ratio = self._products(parameters)
        if t is None:
            return np.nan_to_num(-np.inf)
        if self.sg_mode == "sg_phase":
            return float(angles(t, D0 / parameters[D], parameters[H] / H0))
        if self.sg_mode in ("epsilon", "intrinsic"):
            v = parameters[self.amplitude_key] * ratio * self.u
            return float(logsumexp(angles(t, self.u, v) + self.ld))
        if self.sg_partition:
            return self._partial(t, ratio)
        return self._integrate(t)

    def _integrate(self, t, u=None, ld=None, v=None, lh=None):
        A, C2, S2, z, b = t
        if u is None:
            u, ld, v, lh = self.u, self.ld, self.v, self.lh
        x = np.abs(z - u * b)[:, None] * v
        upper = (u * A - 0.5 * C2 * u**2 + ld)[:, None] + (lh - 0.5 * S2 * v**2) + x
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
        t, ratio = self._products(p)
        if t is None:
            raise ValueError("Invalid posterior waveform")
        if self.sg_mode == "joint":
            limits = self._limits(t, ratio) if self.sg_partition else None
            p[D], p[H] = draw_pair(t, self.priors[D], self.priors[H], random.rng, limits)
        elif self.sg_mode in ("epsilon", "intrinsic"):
            scale = p[self.amplitude_key] * ratio
            p[D], p[H] = draw_pair(t, self.priors[D], None, random.rng, scale=scale)
            for prefix in self.sg_prefixes[1:]:
                p[prefix + "hrss"] = conv.intrinsic_sg_hrss(p[prefix + "intrinsic_epsilon"], p[D])
        r = t[3] - (D0 / p[D]) * t[4]
        p[P] = random.rng.vonmises(-np.angle(r), (p[H] / H0) * abs(r))
        return p


def draw_pair(t, dp, hp, rng, limits=None, scale=None):
    """Draw continuous physical parameters, independently of quadrature nodes."""
    # The log phase integral is separately convex in u and v. Bound it
    # by corner interpolation and add the largest quadratic chord errors.
    d = edges(dp, 160)
    u = D0 / d
    relative = limits is not None and bool(limits[2])
    if scale is not None or relative:
        # w = v/u. At fixed w, bound the squared norm over phase.
        # At fixed u, the quadratic coefficient in w is S2*u**2.
        if relative:
            lo, hi, _ = limits
            w = np.geomspace(max(lo, d[0] * hp.minimum / H0) / D0,
                             min(hi, d[-1] * hp.maximum / H0) / D0, 161)
        else:
            w = np.array([scale])
        f = angles(t, u[:, None], u[:, None] * w)
        norm = t[1] + w**2 * t[2] + 2 * w * abs(t[4])
        top = np.maximum(f[:-1], f[1:]) + norm * np.diff(u)[:, None]**2 / 8
        if relative:
            top = np.maximum(top[:, :-1], top[:, 1:]) + t[2] * (u[:-1, None] * np.diff(w))**2 / 8
            top[u[1:, None] * w[:-1] >= hp.maximum / H0] = -np.inf
            top[u[:-1, None] * w[1:] <= hp.minimum / H0] = -np.inf
        else:
            top = top[:, 0]
    else:
        h = edges(hp, 160)
        if limits:
            lo, hi, _ = limits
            h = np.geomspace(max(h[0], lo * H0), min(h[-1], hi * H0), len(h))
        v = h / H0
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
    if scale is not None:
        cap = top + np.log(m) + 1.0e-9
        logw = cap + np.log(np.diff(d))
    elif relative:
        # dh/h = dw/w. Propose uniformly in log w, then apply the original h bounds.
        cap = top + np.log(m[:, None]) + 1.0e-9
        logw = cap + np.log(np.diff(d)[:, None]) + np.log(np.diff(np.log(w)))
    else:
        cap = top + np.log(m[:, None]) + np.log(hp.prob(h[:-1])[None, :]) + 1.0e-9
        logw = cap + np.log(np.diff(d)[:, None]) + np.log(np.diff(h)[None, :])
    cdf = np.cumsum(np.exp(logw.ravel() - logw.max()))
    cdf /= cdf[-1]
    for _ in range(1024):
        k = np.searchsorted(cdf, rng.random(64), side="right")
        if scale is not None:
            a = rng.uniform(d[k], d[k + 1])
            q = H0 * scale * D0 / a
            loga = angles(t, D0 / a, q / H0) + np.log(dp.prob(a)) - cap[k]
        elif relative:
            i, j = np.unravel_index(k, top.shape)
            a = rng.uniform(d[i], d[i + 1])
            q = H0 * D0 / a * np.exp(rng.uniform(np.log(w[j]), np.log(w[j + 1])))
            loga = angles(t, D0 / a, q / H0) + np.log(dp.prob(a)) - cap[i, j]
        else:
            i, j = np.unravel_index(k, top.shape)
            a = rng.uniform(d[i], d[i + 1])
            q = rng.uniform(h[j], h[j + 1])
            loga = angles(t, D0 / a, q / H0) + np.log(dp.prob(a)) + np.log(hp.prob(q)) - cap[i, j]
        if np.any(loga > 0) or not np.isfinite(loga).all():
            raise ArithmeticError("Invalid rejection bound or density")
        accept = np.log(rng.random(len(k))) < loga
        if relative:
            accept &= (q >= hp.minimum) & (q <= hp.maximum)
        ok = np.flatnonzero(accept)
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
            if k in likelihood.priors:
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
