"""Gaussian likelihood for a CBC and coherent, shared-sky sine-Gaussians."""

import numpy as np
from scipy.special import i0e, logsumexp, roots_legendre

from bilby.core.prior import Uniform, LogUniform, DeltaFunction
from bilby.core.utils import random
from bilby.core.utils.parallel import sampling_convenience_dump as context
from bilby.gw import conversion as conv
from bilby.gw.prior import ConditionalUpperBoundedLogUniform, Quadratures, UniformSourceFrame
from bilby.gw.source import cbc_plus_sine_gaussians, sinegaussian
from .base import GravitationalWaveTransient

D, H, P = "luminosity_distance", "sine_gaussian_0_hrss", "sine_gaussian_0_phase_offset"
E = "sg_epsilon"
D0 = 1000.0
H0 = conv.intrinsic_sg_hrss(1., D0)
REF = {D: D0, H: H0, P: 0.0}
INTRINSIC_AMPLITUDES = {"intrinsic": "intrinsic_epsilon", "intrinsic_mass_scaled": "mass_scaled_epsilon"}
INTRINSIC_INTEGRALS = (
    "explicit", "distance", "amplitude", "phase",
    "distance_amplitude", "distance_phase", "amplitude_phase", "all",
)


def angles(t, u, v, phase=None):
    """Log likelihood ratio at fixed scales, averaging over phase if omitted."""
    A, C2, S2, z, b = t
    r = z - u * b
    if phase is not None:
        return u * A - (C2 * u * u + S2 * v * v) / 2 + v * (np.exp(1j * phase) * r).real
    x = v * abs(r)
    return u * A - (C2 * u * u + S2 * v * v) / 2 + x + np.log(i0e(x))


def _uniform_phase(prior):
    return type(prior) is Uniform and np.allclose(
        [prior.minimum, prior.maximum], [-np.pi, np.pi], rtol=0, atol=1.e-12
    )


def _quadrature_loglr(terms, u):
    """Log likelihood ratio after integrating both quadratures of each SG."""
    A, C2, lam, z, b = terms
    scale = np.asarray(u)[..., None]
    r = scale * (z - scale * b)
    power = scale**2 * lam
    # Each eigenmode has two unit-normal coordinates, hence a full log
    # determinant per complex mode. Retain the normalization for evidence.
    correction = 0.5 * abs(r)**2 / (1 + power) - np.log1p(power)
    return u * A - 0.5 * C2 * u**2 + correction.sum(axis=-1)


def edges(prior, panels):
    grid = np.linspace if prior.minimum == 0 else np.geomspace
    return grid(prior.minimum, prior.maximum, panels + 1)


def _coefficient_edges(prior, panels):
    # Resolve weak SGs even under a broad uniform prior starting at zero.
    # The integration weights still use the actual prior and panel widths.
    if type(prior) is Uniform:
        return prior.minimum + (prior.maximum - prior.minimum) * np.linspace(0., 1., panels + 1)**3
    return edges(prior, panels)


def rule(prior, order, linear=False, breaks=()):
    # Uniform h gets equal-width panels even in a subinterval away from zero.
    e = edges(prior, 24)
    if len(breaks):
        e = np.unique(np.r_[e, np.clip(breaks, e[0], e[-1])])
    if linear:
        e = np.linspace(prior.minimum, prior.maximum, 25)
    return _panel_rule(prior, order, e)


def _panel_rule(prior, order, e):
    t, w = roots_legendre(order)
    half = np.diff(e)[:, None] / 2
    x = (e[:-1, None] + half * (1 + t)).ravel()
    weight = (half * w).ravel() * prior.prob(x)
    return x, np.log(weight)


class JointCBCSGTransient(GravitationalWaveTransient):
    """Average over SG phase alone or jointly with distance and SG amplitude.

    Requires detector-frame parameters and independent priors on luminosity
    distance and SG phases. Intrinsic amplitudes can also use conditional
    log-uniform priors ordered by the preceding coefficient. Use
    generate_joint_parameters for posterior conversion. Native CBC phase
    marginalization must be off.

    In joint mode, sg_partition="epsilon" or "snr" restricts the integral
    to [sg_lower, sg_upper) without renormalizing the hrss prior. Epsilon
    is the ratio of SG to CBC polarization norms in the common detector
    band. SNR is the SG network optimal SNR, including calibration.
    In epsilon mode supply a log-uniform sg_epsilon prior instead of hrss.
    Only distance and SG phase are integrated. The physical hrss follows
    from the distance, waveform shapes and sampled amplitude ratio.
    In intrinsic mode each sine_gaussian_i_intrinsic_epsilon multiplies a
    fixed SG template. In intrinsic_mass_scaled mode each
    sine_gaussian_i_mass_scaled_epsilon sets the zero-phase plus peak in
    units of GM/(c^2 d_L) for detector-frame total mass M. In both modes
    all components scale as 1 / luminosity_distance.
    By default integrate distance and the first SG phase. For intrinsic
    amplitudes only, sg_marginalize selects explicit, distance, amplitude,
    phase, distance_amplitude, distance_phase, amplitude_phase or all.
    Amplitude and phase apply to every SG. With Quadratures priors and
    either all or amplitude_phase, integrate all SG amplitudes and phases
    analytically. Otherwise multiple SGs use sg_points fixed Sobol points
    (default 65536) and an analytic first phase integral when selected.
    Integrating a Quadratures radius alone also uses Sobol points.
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
        sg_marginalize=None,
        sg_points=None,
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
        self.intrinsic = sg_mode in INTRINSIC_AMPLITUDES
        if (sg_mode not in ("joint", "sg_phase", "epsilon", *INTRINSIC_AMPLITUDES)
                or int(sg_order) != sg_order or sg_order < 2):
            raise ValueError("Invalid mode or order")
        if waveform_generator.frequency_domain_source_model is not cbc_plus_sine_gaussians:
            raise ValueError("Expected cbc_plus_sine_gaussians")
        self.sg_partition = sg_partition
        self.sg_marginalize = sg_marginalize
        self.sg_points = None
        if sg_marginalize is not None and (
            not self.intrinsic or sg_marginalize not in INTRINSIC_INTEGRALS
        ):
            raise ValueError("Invalid sg_marginalize selection for intrinsic mode")
        self.sg_lower = float(sg_lower)
        self.sg_upper = np.inf if sg_upper is None else float(sg_upper)
        if sg_partition is not None:
            if (sg_mode != "joint" or sg_partition not in ("snr", "epsilon")
                    or not 0 <= self.sg_lower < self.sg_upper):
                raise ValueError("Invalid joint SG partition")
        elif self.sg_lower != 0 or sg_upper is not None:
            raise ValueError("Bounds require an SG partition")
        sg = {k for k in priors if "sine_gaussian" in k or k == E}
        amplitude = INTRINSIC_AMPLITUDES.get(sg_mode, "hrss")
        self.amplitude_field = amplitude
        count = sum(k.endswith("_" + amplitude) for k in sg) if self.intrinsic else 1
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
        if self.intrinsic and any(priors[prefix + amplitude].minimum < 0 for prefix in self.sg_prefixes):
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
        self.analytic_quadratures = False
        quadratures = self.intrinsic and type(hp) is Quadratures
        if self.intrinsic:
            for prefix in self.sg_prefixes:
                if (type(priors[prefix + amplitude]) is Quadratures) != quadratures:
                    raise ValueError("Use Quadratures for every SG or none")
                if quadratures and not _uniform_phase(priors[prefix + "phase_offset"]):
                    raise ValueError("Quadratures requires independent Uniform(-pi, pi) phases")
        if (sg_mode == "epsilon" or sg_partition) and type(hp) is not LogUniform:
            raise ValueError("Require a log-uniform amplitude prior")
        if sg_marginalize is not None:
            groups = ("distance", "amplitude", "phase") if sg_marginalize == "all" else sg_marginalize.split("_")
            keys = self._intrinsic_keys(priors, groups)
            self.analytic_quadratures = quadratures and "amplitude" in groups and "phase" in groups
            if self.analytic_quadratures:
                # The network matrix stores SG 0 last.
                self._sg_sigma = np.array([priors[prefix + amplitude].sigma for prefix in self._network_prefixes])
            elif ((count > 1 and ("amplitude" in groups or "phase" in groups))
                  or (quadratures and "amplitude" in groups)):
                points = 65536 if sg_points is None else sg_points
                if int(points) != points or points < 2 or int(points) & (int(points) - 1):
                    raise ValueError("sg_points must be a power of two greater than one")
                self.sg_points = int(points)
        elif (
            type(dp) not in (Uniform, UniformSourceFrame)
            or dp.minimum <= 0
            or (not quadratures and type(hp) not in (Uniform, LogUniform))
            or hp.minimum < 0
            or (type(hp) is LogUniform and hp.minimum <= 0)
            or not _uniform_phase(ph)
        ):
            raise ValueError("Unsupported physical prior")
        if sg_points is not None and self.sg_points is None:
            raise ValueError("sg_points only applies to numerical Sobol integration")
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
        if sg_marginalize is None:
            keys = (P,) if sg_mode == "sg_phase" else (D, H, P)
        if self.intrinsic:
            # Bilby also collects derived physical amplitudes from each draw.
            keys += tuple(prefix + "hrss" for prefix in self.sg_prefixes if prefix + "hrss" not in keys)
        self._marginalized_parameters.extend(keys)
        for k in keys:
            if k in priors:
                peak = self.priors[k].minimum if self.intrinsic and k.endswith(amplitude) else REF.get(k, 0.)
                priors[k] = DeltaFunction(peak=peak, name=k)
        if self.sg_points is not None:
            self._sg_nodes = self._sobol_nodes(seed=0)
        elif D in keys:
            d, self.ld = rule(dp, self.sg_order)
            self.u = D0 / d
        if self.intrinsic and self.amplitude_key in keys and not quadratures and self.sg_points is None:
            self.epsilon, self.le = _panel_rule(hp, self.sg_order, _coefficient_edges(hp, 24))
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
            sg_marginalize=self.sg_marginalize,
            sg_amplitude_prior=type(self.priors[self.amplitude_key]).__name__,
            sg_analytic_quadratures=self.analytic_quadratures,
            sg_points=self.sg_points,
            sg_order=self.sg_order,
            sg_panels=24,
            sg_reference={D: D0, self.amplitude_key: 1., P: 0.} if self.sg_mode == "intrinsic_mass_scaled" else REF.copy(),
            sg_integrated=[k for k in self.marginalized_parameters if k in self.priors],
            sg_partition=self.sg_partition,
            sg_lower=self.sg_lower,
            sg_upper=self.sg_upper if np.isfinite(self.sg_upper) else None,
        )

    def _intrinsic_keys(self, priors, groups):
        keys = []
        if "distance" in groups:
            if type(priors[D]) not in (Uniform, UniformSourceFrame) or priors[D].minimum <= 0:
                raise ValueError("Unsupported distance prior")
            keys.append(D)
        previous = None
        for prefix in self.sg_prefixes:
            key = prefix + self.amplitude_field
            if "amplitude" in groups:
                prior = priors[key]
                if type(prior) is ConditionalUpperBoundedLogUniform:
                    if (previous is None or prior.upper_bound_name != previous
                            or prior.minimum > priors[previous].minimum):
                        raise ValueError("Expected a log-uniform bound from the preceding SG")
                    maximum = prior.reference_params["maximum"]
                elif type(prior) in (LogUniform, Uniform, Quadratures):
                    maximum = prior.maximum
                else:
                    raise ValueError("Unsupported intrinsic amplitude prior")
                if type(prior) is not Quadratures and (
                    not np.isfinite(maximum) or (type(prior) is not Uniform and prior.minimum <= 0)
                ):
                    raise ValueError("Invalid intrinsic amplitude bounds")
                keys.append(key)
                previous = key
            if "phase" in groups:
                key = prefix + "phase_offset"
                if not _uniform_phase(priors[key]):
                    raise ValueError("Integrated SG phases require Uniform(-pi, pi)")
                keys.append(key)
        for key, prior in priors.items():
            if key not in keys and set(getattr(prior, "required_variables", ())).intersection(keys):
                raise ValueError(f"{key} depends on a marginalized parameter")
        return tuple(keys)

    def _sobol_nodes(self, seed):
        """Integrate in prior quantiles, except for log distance with its Jacobian."""
        from scipy.stats.qmc import Sobol

        keys = [k for k in self.marginalized_parameters if k != P and k in self.priors]
        cube = Sobol(len(keys), scramble=True, seed=seed).random_base2(self.sg_points.bit_length() - 1)
        nodes = {}
        log_weight = -np.log(self.sg_points)
        for key, x in zip(keys, cube.T):
            prior = self.priors[key]
            if key == D:
                width = np.log(prior.maximum / prior.minimum)
                d = prior.minimum * np.exp(width * x)
                nodes[key] = d
                log_weight = log_weight + np.log(d * width * prior.prob(d))
            elif type(prior) is ConditionalUpperBoundedLogUniform:
                # The preceding coefficient sets the conditional normalization
                # as well as the upper limit. Do not sort independent draws.
                hi = np.minimum(nodes[prior.upper_bound_name], prior.reference_params["maximum"])
                nodes[key] = prior.minimum * np.exp(x * np.log(hi / prior.minimum))
            else:
                nodes[key] = prior.rescale(x)
        return nodes, log_weight

    @property
    def _network_prefixes(self):
        return self.sg_prefixes[1:] + self.sg_prefixes[:1]

    def _intrinsic_hrss(self, parameters, prefix, epsilon, distance):
        if self.sg_mode == "intrinsic_mass_scaled":
            return conv.mass_scaled_sg_hrss(
                epsilon, distance, conv._sg_detector_mass(parameters),
                parameters[prefix + "Q"], parameters[prefix + "frequency"]
            )
        return conv.intrinsic_sg_hrss(epsilon, distance)

    def _network_products(self, parameters):
        """Complex data vector and Hermitian Gram matrix in order CBC, SG 1..N-1, SG 0."""
        p = {k: v for k, v in parameters.items() if "sine_gaussian" not in k}
        p[D] = D0
        p.update(self.get_sky_frame_parameters(p))
        cbc = self.waveform_generator.frequency_domain_strain(p)
        if cbc is None:
            return None
        waves = [cbc]
        for prefix in self._network_prefixes:
            shape = {k: parameters[prefix + k] for k in ("Q", "frequency", "time_offset")}
            hrss = self._intrinsic_hrss(parameters, prefix, 1., D0)
            waves.append(sinegaussian(self.waveform_generator.frequency_array, hrss=hrss, **shape))
        z = np.zeros(len(waves), complex)
        gram = np.zeros((len(waves), len(waves)), complex)
        for ifo in self.interferometers:
            h = [self._compute_full_waveform(wave, ifo, p) for wave in waves]
            for i, a in enumerate(h):
                z[i] += np.conj(ifo.inner_product(a))
                gram[i, i] += ifo.optimal_snr_squared(a).real
                for j in range(i):
                    gram[j, i] += ifo.template_template_inner_product(h[j], a)
                    gram[i, j] = gram[j, i].conjugate()
        if not (np.isfinite(gram).all() and np.isfinite(z).all()):
            raise FloatingPointError("Nonfinite products")
        return z, gram

    def _quadrature_terms(self, products):
        """Diagonalize the prior-scaled SG block once for every distance."""
        z, gram = products
        sigma = self._sg_sigma
        matrix = gram[1:, 1:] * np.outer(sigma, sigma)
        lam, basis = np.linalg.eigh(matrix)
        # Coincident bursts may give roundoff-sized negative eigenvalues.
        if lam[0] < -1.e-12 * max(1., lam[-1]):
            raise FloatingPointError("Indefinite SG Gram matrix")
        lam = np.maximum(lam, 0.)
        transform = sigma[:, None] * basis
        data = np.einsum("i,ij->j", z[1:], transform)
        overlap = np.einsum("i,ij->j", gram[0, 1:], transform)
        return (z[0].real, gram[0, 0].real, lam, data, overlap), transform

    def _draw_quadratures(self, p):
        products = self._network_products(p)
        if products is None:
            raise ValueError("Invalid posterior waveform")
        terms, transform = self._quadrature_terms(products)
        if D in self.marginalized_parameters:
            p[D] = _draw_quadrature_distance(terms, self.priors[D], random.rng)
        u = D0 / p[D]
        _, _, lam, z, b = terms
        precision = 1 + u**2 * lam
        mean = u * (z - u * b).conj() / precision
        x, y = random.rng.normal(size=(2, len(lam)))
        modes = mean + (x + 1j * y) / np.sqrt(precision)
        amplitudes = np.einsum("ij,j->i", transform, modes)
        for prefix, a in zip(self._network_prefixes, amplitudes):
            p[prefix + self.amplitude_field] = abs(a)
            p[prefix + "phase_offset"] = np.angle(a)

    def _multi_integrand(self, products, parameters, grid):
        z, gram = products
        nodes, weight = grid
        p = {**parameters, **nodes}
        u = D0 / p[D]
        v = u * p[self.amplitude_key]
        # Combine the CBC and all SGs except SG 0 before its phase integral.
        # Keeping w^H G w includes interference even for coincident bursts.
        w = np.ones((len(self.sg_prefixes), self.sg_points), complex)
        for i, prefix in enumerate(self.sg_prefixes[1:], 1):
            w[i] = p[prefix + self.amplitude_field] * np.exp(1j * p[prefix + "phase_offset"])
        A = np.einsum("i,ik->k", z[:-1], w).real
        C2 = np.einsum("ik,ij,jk->k", w.conj(), gram[:-1, :-1], w).real
        b = np.einsum("i,ik->k", gram[:-1, -1], w.conj())
        t = A, C2, gram[-1, -1].real, z[-1], b
        phase = None if P in self.marginalized_parameters else p[P]
        return angles(t, u, v, phase) + weight, z[-1] - u * b

    def sg_quadrature_diagnostics(self, parameters):
        """Compare nested half/full Sobol rules and report effective node count."""
        if self.sg_points is None:
            raise ValueError("Diagnostics require multi-SG Sobol integration")
        logw, _ = self._multi_integrand(self._network_products(parameters), parameters, self._sg_nodes)
        full = logsumexp(logw)
        half = logsumexp(logw[:self.sg_points // 2]) + np.log(2)
        return dict(log_likelihood_ratio=full, change=full - half,
                    effective_points=1 / np.sum(np.exp(2 * (logw - full))))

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
        if self.intrinsic:
            # C contains the CBC and all SGs with sampled phases. Isolate
            # SG 0 so <C,S> includes every overlap with its unknown phase.
            first = {
                k: p.pop("sine_gaussian_0_" + k)
                for k in ("hrss", "phase_offset", "Q", "time_offset", "frequency")
            }
            p.pop(self.amplitude_key, None)
            first["hrss"] = self._intrinsic_hrss(parameters, self.sg_prefixes[0], 1., D0)
            sg0 = sinegaussian(self.waveform_generator.frequency_array, **first)
        wave = self.waveform_generator.frequency_domain_strain(p)
        if wave is None:
            return None, None
        cbc = wave if self.intrinsic else wave.component_polarizations["cbc"]
        ratio = 1.0 if self.intrinsic else None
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
            if self.intrinsic:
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
        if self.analytic_quadratures or self.sg_points is not None:
            products = self._network_products(parameters)
            if products is None:
                return np.nan_to_num(-np.inf)
            if self.analytic_quadratures:
                terms, _ = self._quadrature_terms(products)
                if D in self.marginalized_parameters:
                    return float(logsumexp(_quadrature_loglr(terms, self.u) + self.ld))
                return float(_quadrature_loglr(terms, D0 / parameters[D]))
            logw, _ = self._multi_integrand(products, parameters, self._sg_nodes)
            return float(logsumexp(logw))
        t, ratio = self._products(parameters)
        if t is None:
            return np.nan_to_num(-np.inf)
        if self.sg_mode == "sg_phase":
            return float(angles(t, D0 / parameters[D], parameters[H] / H0))
        if self.sg_marginalize == "all":
            # One SG. Its physical scale v = u * epsilon varies across distance rows.
            return self._integrate(t, self.u, self.ld, self.u[:, None] * self.epsilon, self.le)
        if self.sg_marginalize is not None:
            keys = self.marginalized_parameters
            phase = None if P in keys else parameters[P]
            if D in keys:
                u, ld = self.u[:, None], self.ld[:, None]
            else:
                u, ld = D0 / parameters[D], 0.
            if self.amplitude_key in keys:
                eps, le = self.epsilon, self.le
            else:
                eps, le = parameters[self.amplitude_key], 0.
            return float(logsumexp(angles(t, u, u * eps, phase) + ld + le))
        if self.sg_mode == "epsilon" or self.intrinsic:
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
        if self.intrinsic:
            keys = self.marginalized_parameters
            if self.analytic_quadratures:
                self._draw_quadratures(p)
            elif self.sg_points is not None:
                products = self._network_products(p)
                if products is None:
                    raise ValueError("Invalid posterior waveform")
                # A fresh scramble gives continuous, joint importance draws.
                # The likelihood itself always uses the same fixed nodes.
                grid = self._sobol_nodes(seed=int(random.rng.integers(2**32)))
                logw, residual = self._multi_integrand(products, p, grid)
                i = random.rng.choice(self.sg_points, p=np.exp(logw - logsumexp(logw)))
                p.update({k: x[i] for k, x in grid[0].items()})
                r = residual[i]
            else:
                t, _ = self._products(p)
                if t is None:
                    raise ValueError("Invalid posterior waveform")
                if D in keys or self.amplitude_key in keys:
                    p[D], p[self.amplitude_key] = self._draw_intrinsic(t, p)
                r = t[3] - (D0 / p[D]) * t[4]
            if P in keys and not self.analytic_quadratures:
                p[P] = random.rng.vonmises(-np.angle(r), p[self.amplitude_key] * D0 / p[D] * abs(r))
            for prefix in self.sg_prefixes:
                p[prefix + "hrss"] = self._intrinsic_hrss(p, prefix, p[prefix + self.amplitude_field], p[D])
            return p
        t, ratio = self._products(p)
        if t is None:
            raise ValueError("Invalid posterior waveform")
        if self.sg_mode == "joint":
            limits = self._limits(t, ratio) if self.sg_partition else None
            p[D], p[H] = draw_pair(t, self.priors[D], self.priors[H], random.rng, limits)
        elif self.sg_mode == "epsilon":
            scale = p[self.amplitude_key] * ratio
            p[D], p[H] = draw_pair(t, self.priors[D], None, random.rng, scale=scale)
        r = t[3] - (D0 / p[D]) * t[4]
        p[P] = random.rng.vonmises(-np.angle(r), (p[H] / H0) * abs(r))
        return p

    def _draw_intrinsic(self, t, p):
        """Continuous rejection draw, holding any sampled scales and phase fixed."""
        dp = self.priors[D] if D in self.marginalized_parameters else None
        ep = self.priors[self.amplitude_key] if self.amplitude_key in self.marginalized_parameters else None
        phase = None if P in self.marginalized_parameters else p[P]
        d = edges(dp, 160) if dp is not None else np.repeat(p[D], 2)
        e = _coefficient_edges(ep, 160) if ep is not None else np.repeat(p[self.amplitude_key], 2)
        u = D0 / d[:, None]
        # Bound interpolation error first in u, then in epsilon. At fixed
        # epsilon the curvature is bounded below by -||C + epsilon S||^2.
        f = angles(t, u, u * e, phase)
        norm = t[1] + t[2] * e**2 + 2 * abs(t[4]) * e
        top = np.maximum(f[:-1], f[1:]) + norm * np.diff(u, axis=0)**2 / 8
        top = np.maximum(top[:, :-1], top[:, 1:]) + t[2] * (u[:-1] * np.diff(e))**2 / 8
        cap = top + 1.e-9
        if dp is not None:
            cap += np.log(_distance_cap(dp, d))[:, None]
        if ep is not None:
            cap += np.log(ep.prob(e[:-1]))
        mass = np.exp(cap - cap.max())
        if dp is not None:
            mass *= np.diff(d)[:, None]
        if ep is not None:
            mass *= np.diff(e)
        cdf = np.cumsum(mass.ravel())
        cdf /= cdf[-1]
        rng = random.rng
        for _ in range(1024):
            i, j = np.unravel_index(np.searchsorted(cdf, rng.random(64), side="right"), cap.shape)
            a = rng.uniform(d[i], d[i + 1])
            q = rng.uniform(e[j], e[j + 1])
            loga = angles(t, D0 / a, q * D0 / a, phase) - cap[i, j]
            if dp is not None:
                loga += np.log(dp.prob(a))
            if ep is not None:
                loga += np.log(ep.prob(q))
            if np.any(loga > 0) or not np.isfinite(loga).all():
                raise ArithmeticError("Invalid rejection bound or density")
            ok = np.flatnonzero(np.log(rng.random(len(i))) < loga)
            if len(ok):
                return a[ok[0]], q[ok[0]]
        raise RuntimeError("Refine reconstruction grid and retry conversion")


def _distance_cap(dp, d):
    # Uniform or piecewise-linear distance density. Include interior knots.
    m = dp.prob(d)
    m = np.maximum(m[:-1], m[1:])
    if type(dp) is UniformSourceFrame:
        idx = np.clip(np.searchsorted(d, dp.xx) - 1, 0, len(m) - 1)
        np.maximum.at(m, idx, dp.prob(dp.xx))
    return m


def _draw_quadrature_distance(terms, dp, rng):
    """Continuous rejection draw under the SG-marginalized distance density."""
    _, C2, lam, z, b = terms
    d = edges(dp, 160)
    u = D0 / d
    f = _quadrature_loglr(terms, u)
    # The second derivative of log integral is bounded below by minus
    # E[||CBC + SG||^2]. Bound this expectation on each interval by twice
    # the sum of the CBC norm squared and the SG second moment. Each
    # complex mode contributes its squared mean and two real variances.
    q_min = 1 + u[1:, None]**2 * lam
    residual = abs(z - u[:, None] * b)
    mean_max = u[:-1, None] * np.maximum(residual[:-1], residual[1:]) / q_min
    curvature = 2 * (C2 + np.sum(lam * (mean_max**2 + 2 / q_min), axis=1))
    top = np.maximum(f[:-1], f[1:]) + curvature * np.diff(u)**2 / 8
    cap = top + np.log(_distance_cap(dp, d)) + 1.e-9
    cdf = np.cumsum(np.exp(cap - cap.max()) * np.diff(d))
    cdf /= cdf[-1]
    for _ in range(1024):
        i = np.searchsorted(cdf, rng.random(64), side="right")
        a = rng.uniform(d[i], d[i + 1])
        loga = _quadrature_loglr(terms, D0 / a) + np.log(dp.prob(a)) - cap[i]
        if np.any(loga > 0) or not np.isfinite(loga).all():
            raise ArithmeticError("Invalid quadrature rejection bound or density")
        ok = np.flatnonzero(np.log(rng.random(len(i))) < loga)
        if len(ok):
            return a[ok[0]]
    raise RuntimeError("Refine reconstruction grid and retry conversion")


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
    m = _distance_cap(dp, d)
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
