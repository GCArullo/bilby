import numpy as np
import pytest
from scipy.integrate import quad

import bilby


def _setup():
    bilby.core.utils.random.seed(1)
    interferometers = bilby.gw.detector.InterferometerList(["H1", "L1"])
    interferometers.set_strain_data_from_power_spectral_densities(
        sampling_frequency=1024,
        duration=4,
        start_time=-2,
    )
    waveform_generator = bilby.gw.waveform_generator.WaveformGenerator(
        duration=4,
        sampling_frequency=1024,
        frequency_domain_source_model=bilby.gw.source.cbc_plus_sine_gaussians,
        parameter_conversion=bilby.gw.conversion.convert_to_cbc_plus_sine_gaussian_parameters,
        waveform_arguments=dict(
            waveform_approximant="IMRPhenomPv2",
            reference_frequency=50,
            minimum_frequency=20,
        ),
    )
    parameters = dict(
        mass_1=36.0, mass_2=29.0, a_1=0.4, a_2=0.3, tilt_1=0.5, tilt_2=1.0,
        phi_12=1.7, phi_jl=0.3, luminosity_distance=1000.0, theta_jn=0.4,
        psi=2.659, phase=1.3, geocent_time=0.0, ra=1.375, dec=-1.2108,
        sine_gaussian_0_hrss=3e-23, sine_gaussian_0_Q=8.0,
        sine_gaussian_0_frequency=120.0, sine_gaussian_0_time_offset=0.01,
        sine_gaussian_0_phase_offset=0.4,
    )
    interferometers.inject_signal(
        waveform_generator=waveform_generator, parameters=parameters
    )
    return interferometers, waveform_generator, parameters


@pytest.mark.parametrize("case", ["ordinary", "cbc_null", "negative_overlap"])
def test_cbc_plus_sine_gaussians_distance_marginalization(tmp_path, case):
    interferometers, waveform_generator, parameters = _setup()
    if case == "cbc_null":
        interferometers = bilby.gw.detector.InterferometerList(interferometers[:1])
        interferometer = interferometers[0]
        parameters.update(a_1=0.0, a_2=0.0, theta_jn=np.pi / 2)
        plus = interferometer.antenna_response(
            parameters["ra"], parameters["dec"], parameters["geocent_time"], 0, "plus"
        )
        cross = interferometer.antenna_response(
            parameters["ra"], parameters["dec"], parameters["geocent_time"], np.pi / 4, "plus"
        )
        # An edge-on, nonspinning CBC is invisible at this polarization angle;
        # the SG's circular polarization still has a nonzero detector response.
        parameters["psi"] = np.arctan2(-plus, cross) / 2
        interferometers.set_strain_data_from_zero_noise(
            sampling_frequency=1024, duration=4, start_time=-2
        )
        interferometers.inject_signal(
            waveform_generator=waveform_generator, parameters=parameters
        )
    distance_prior = bilby.gw.prior.UniformSourceFrame(
        minimum=200, maximum=3000, name="luminosity_distance"
    )
    if case == "negative_overlap":
        parameters.update(sine_gaussian_0_hrss=5e-21, sine_gaussian_0_phase_offset=0.0)
        # This also exercises accurate integration near a distance endpoint.
        distance_prior = bilby.core.prior.TruncatedGaussian(
            mu=1000, sigma=100, minimum=200, maximum=3000, name="luminosity_distance"
        )
    priors = bilby.gw.prior.BBHPriorDict()
    priors["luminosity_distance"] = distance_prior
    marginalized = bilby.gw.likelihood.GravitationalWaveTransient(
        interferometers=interferometers,
        waveform_generator=waveform_generator,
        priors=priors,
        distance_marginalization=True,
        distance_marginalization_lookup_table=str(tmp_path / "lookup.npz"),
    )
    non_marginalized = bilby.gw.likelihood.GravitationalWaveTransient(
        interferometers=interferometers,
        waveform_generator=waveform_generator,
    )

    distances = np.linspace(200, 3000, 1000)
    ln_likes = np.array([
        non_marginalized.log_likelihood_ratio(
            dict(parameters, luminosity_distance=distance)
        )
        for distance in distances
    ])
    log_post_peak = max(ln_likes + distance_prior.ln_prob(distances))

    def integrand(distance):
        return np.exp(
            non_marginalized.log_likelihood_ratio(
                dict(parameters, luminosity_distance=distance)
            ) + distance_prior.ln_prob(distance) - log_post_peak
        )

    expected = np.log(quad(integrand, 200, 3000, epsabs=1e-10, epsrel=1e-10)[0]) + log_post_peak

    ln_like = marginalized.log_likelihood_ratio(
        dict(parameters, luminosity_distance=marginalized._ref_dist)
    )
    assert ln_like == pytest.approx(expected, abs=0.005 if case == "ordinary" else 1e-6)


def test_distance_lookup_rejects_mismatched_prior(monkeypatch):
    likelihood = bilby.gw.likelihood.GravitationalWaveTransient.__new__(
        bilby.gw.likelihood.GravitationalWaveTransient
    )
    likelihood._distance_array = np.linspace(200, 3000, 10)
    likelihood.distance_prior_array = np.ones(10) / 2800
    likelihood._ref_dist = 1000.0
    likelihood.phase_marginalization = False
    lookup = dict(
        distance_array=likelihood._distance_array,
        prior_array=likelihood.distance_prior_array * np.linspace(1, 2, 10),
        reference_distance=likelihood._ref_dist,
        phase_marginalization=False,
        lookup_table=np.zeros((4, 8)),
    )
    rebuilt = []

    def rebuild():
        rebuilt.append(True)
        likelihood._dist_margd_loglikelihood_array = np.ones((4, 8))

    monkeypatch.setattr(likelihood, "_create_lookup_table", rebuild)
    likelihood._setup_distance_marginalization(lookup)
    assert rebuilt == [True]


def test_cbc_plus_sine_gaussians_rejects_distance_marginalization():
    interferometers, waveform_generator, _ = _setup()
    with pytest.raises(
        ValueError,
        match="distance_marginalization=True is not supported",
    ):
        bilby.gw.likelihood.StudentTGravitationalWaveTransient(
            interferometers=interferometers,
            waveform_generator=waveform_generator,
            priors=bilby.gw.prior.BBHPriorDict(),
            distance_marginalization=True,
            nu=8.0,
        )


def test_joint_distance_hrss_phase_marginalization():
    from pandas import DataFrame
    from scipy.special import logsumexp
    from bilby.gw.likelihood.joint_cbc_sg import (
        D, H, P, REF, JointCBCSGTransient, angles, generate_joint_parameters,
    )

    ifos, generator, point = _setup()
    physical = bilby.core.prior.PriorDict({
        D: bilby.gw.prior.UniformSourceFrame(minimum=10, maximum=20000, name=D),
        H: bilby.core.prior.LogUniform(1e-24, 1e-20, name=H),
        P: bilby.core.prior.Uniform(-np.pi, np.pi, name=P, boundary="periodic"),
    })
    for key in ("sine_gaussian_0_frequency", "sine_gaussian_0_time_offset", "sine_gaussian_0_Q"):
        physical[key] = bilby.core.prior.DeltaFunction(point[key], name=key)
    search = physical.copy()
    joint = JointCBCSGTransient(ifos, generator, priors=search)
    explicit = bilby.gw.likelihood.GravitationalWaveTransient(ifos, generator)
    assert not search.non_fixed_keys
    assert joint.marginalized_parameters == [D, H, P]
    stats = joint.stats(point)
    phases = np.linspace(-np.pi, np.pi, 512, endpoint=False)
    ratios = [explicit.log_likelihood_ratio({**point, D: 850, P: phi}) for phi in phases]
    np.testing.assert_allclose(angles(stats, 1000 / 850, 3), logsumexp(ratios) - np.log(len(phases)),
                               rtol=0, atol=1e-8)
    grid = angles(stats, joint.u[:, None], joint.v[None, :])
    expected = logsumexp(grid + joint.ld[:, None] + joint.lh)
    assert joint.log_likelihood_ratio(point) == pytest.approx(expected, abs=1e-10)

    truth = {k: v for k, v in point.items() if not k.startswith("sine_gaussian")}
    injected = generate_joint_parameters(truth, likelihood=joint)
    assert injected[D] == truth[D] and H not in injected and P not in injected
    samples = DataFrame([{**point, **REF, "log_likelihood": expected}] * 4)
    posterior = generate_joint_parameters(samples, likelihood=joint, priors=search)
    for k in (D, H, P):
        assert search[k] == physical[k]
        assert posterior[k].nunique() > 1
    for row in posterior.to_dict("records"):
        assert row["log_likelihood"] == expected
        total = row["H1_log_likelihood"] + row["L1_log_likelihood"]
        assert total == pytest.approx(explicit.log_likelihood_ratio(row), abs=1e-8)


def test_sg_partial_evidences_and_direct_epsilon():
    from scipy.special import logsumexp
    from bilby.gw.likelihood.joint_cbc_sg import (
        D, H, P, E, D0, H0, REF, JointCBCSGTransient, angles, generate_joint_parameters,
    )
    from pandas import DataFrame

    ifos, generator, point = _setup()
    physical = bilby.core.prior.PriorDict({
        D: bilby.core.prior.Uniform(10, 20000, name=D),
        H: bilby.core.prior.LogUniform(1e-24, 1e-20, name=H),
        P: bilby.core.prior.Uniform(-np.pi, np.pi, name=P, boundary="periodic"),
    })
    for key in ("sine_gaussian_0_frequency", "sine_gaussian_0_time_offset", "sine_gaussian_0_Q"):
        physical[key] = bilby.core.prior.DeltaFunction(point[key], name=key)
    joint = JointCBCSGTransient(ifos, generator, physical.copy(), sg_order=32)
    wave = generator.frequency_domain_strain({**point, **REF})
    cbc = wave.component_polarizations["cbc"]
    mask = ifos[0].frequency_mask
    c2 = sum(np.sum(abs(cbc[k][mask])**2) for k in ("plus", "cross"))
    s2 = sum(np.sum(abs((wave[k] - cbc[k])[mask])**2) for k in ("plus", "cross"))
    ratio = np.sqrt(c2 / s2)
    t = joint.stats(point)
    for name, bounds in (("epsilon", [0, 0.5, None]), ("snr", [0, 2, 6, 12, 18, 24, None])):
        parts = []
        for lo, hi in zip(bounds, bounds[1:]):
            like = JointCBCSGTransient(ifos, generator, physical.copy(), sg_partition=name,
                                       sg_lower=lo, sg_upper=hi, sg_order=24)
            parts.append(like.log_likelihood_ratio(point))
            row = like.generate_posterior_sample_from_marginalized_likelihood(point)
            v = row[H] / H0
            x = v * row[D] / (D0 * ratio) if name == "epsilon" else v * np.sqrt(t[2])
            assert lo <= x and (hi is None or x < hi)
        assert logsumexp(parts) == pytest.approx(joint.log_likelihood_ratio(point), abs=1e-6)

    del point[H], physical[H]
    physical[E] = bilby.core.prior.LogUniform(0.001, 2, name=E)
    point[E] = 0.8
    like = JointCBCSGTransient(ifos, generator, physical, sg_mode="epsilon", sg_order=32)
    assert physical.non_fixed_keys == [E]
    ref = logsumexp(angles(t, joint.u, ratio * point[E] * joint.u) + joint.ld)
    assert like.log_likelihood_ratio(point) == pytest.approx(ref, abs=1e-8)
    post = generate_joint_parameters(DataFrame([point] * 4), likelihood=like, priors=physical)
    np.testing.assert_allclose(post[H] * post[D] / (H0 * D0 * ratio), post[E])
    assert H not in physical and post[D].nunique() == 4


@pytest.mark.parametrize("count", [1, 3])
def test_intrinsic_sg_common_distance(count):
    from pandas import DataFrame
    from scipy.special import logsumexp
    from bilby.gw.likelihood.joint_cbc_sg import D, P, JointCBCSGTransient, generate_joint_parameters

    ifos, generator, point = _setup()
    point.pop("sine_gaussian_0_hrss")
    priors = bilby.core.prior.PriorDict({D: bilby.core.prior.Uniform(400, 1800, name=D)})
    physical = {k: v for k, v in point.items() if not k.startswith("sine_gaussian_")}
    prefixes = [f"sine_gaussian_{i}_" for i in range(count)]
    for i, prefix in enumerate(prefixes):
        # Deliberately overlapping bursts, with different phases.
        key = prefix + "intrinsic_epsilon"
        point[key] = 3. / (i + 1)
        priors[key] = bilby.core.prior.LogUniform(0.01, 10, name=key)
        for field, value in dict(Q=8., frequency=120. + i, time_offset=.01, phase_offset=.4 + i).items():
            point[prefix + field] = physical[prefix + field] = value
            priors[prefix + field] = bilby.core.prior.DeltaFunction(value, name=prefix + field)
        physical[prefix + "hrss"] = point[key] * 1.e-23
    priors[P] = bilby.core.prior.Uniform(-np.pi, np.pi, name=P)
    like = JointCBCSGTransient(ifos, generator, priors, sg_mode="intrinsic")
    reference = generator.frequency_domain_strain(physical)
    doubled = generator.frequency_domain_strain({**point, D: 2000.})
    for pol in ("plus", "cross"):
        np.testing.assert_allclose(2 * doubled[pol], reference[pol], rtol=1e-10, atol=1e-35)

    # Integrate the full detector strain over phase and distance independently.
    phases = np.linspace(-np.pi, np.pi, 256, endpoint=False)
    distance, weights = np.polynomial.legendre.leggauss(128)
    u = 1000 / (1100 + 700 * distance)
    values = []
    for phi in phases:
        wave = generator.frequency_domain_strain({**physical, P: phi})
        logl = 0.
        for ifo in ifos:
            h = ifo.get_detector_response(wave, physical)
            logl += u * ifo.inner_product(h).real - .5 * u**2 * ifo.optimal_snr_squared(h).real
        values.append(logl)
    expected = logsumexp(values, b=weights / (2 * len(phases)))
    assert like.log_likelihood_ratio(point) == pytest.approx(expected, abs=1e-8)
    post = generate_joint_parameters(DataFrame([point] * 3), likelihood=like, priors=priors)
    assert post[D].nunique() == post[P].nunique() == 3
    for prefix in prefixes:
        np.testing.assert_allclose(post[prefix + "hrss"] * post[D] / 1.e-20,
                                   post[prefix + "intrinsic_epsilon"])
    explicit = bilby.gw.likelihood.GravitationalWaveTransient(ifos, generator)
    for row in post.to_dict("records"):
        total = row["H1_log_likelihood"] + row["L1_log_likelihood"]
        row = {k: v for k, v in row.items() if not k.endswith("_intrinsic_epsilon")}
        assert total == pytest.approx(explicit.log_likelihood_ratio(row), abs=1e-8)


def test_mass_scaled_sg():
    from lal import MRSUN_SI, PC_SI
    from bilby.gw.likelihood.joint_cbc_sg import D, H, JointCBCSGTransient
    from bilby.gw.prior import Quadratures

    ifos, generator, physical = _setup()
    point = {k: v for k, v in physical.items() if not k.startswith("mass_")}
    point.pop(H)
    point.update(chirp_mass=bilby.gw.conversion.component_masses_to_chirp_mass(36., 29.), mass_ratio=29. / 36.)
    priors = {D: bilby.core.prior.Uniform(800, 1200, name=D)}
    units = {}
    for i, (q, f) in enumerate(((.7, 85.), (8., 120.))):
        prefix = f"sine_gaussian_{i}_"
        # Integrate the squared time-domain unit cosine, including its negative-frequency lobe.
        tau = q / (np.sqrt(2) * np.pi * f)
        norm = tau * quad(lambda x: np.exp(-2*x*x) * np.cos(2*np.pi*f*tau*x)**2, -10., 10.)[0]
        units[prefix] = 65. * MRSUN_SI / (1.e9 * PC_SI) * np.sqrt(norm)
        for field, value in dict(Q=q, frequency=f, time_offset=.01, phase_offset=.4 + i).items():
            point[prefix + field] = physical[prefix + field] = value
            priors[prefix + field] = bilby.core.prior.DeltaFunction(value, name=prefix + field)
        point[prefix + "mass_scaled_epsilon"] = .03
        physical[prefix + "hrss"] = .03 * units[prefix]
        priors[prefix + "phase_offset"] = bilby.core.prior.Uniform(-np.pi, np.pi)
    reference = generator.frequency_domain_strain(physical)
    wave = generator.frequency_domain_strain({**point, D: 2000., H: 1.e-19})
    for pol in ("plus", "cross"):
        np.testing.assert_allclose(2 * wave[pol], reference[pol], rtol=1.e-9, atol=1.e-34)

    # At fixed masses and shapes the two models agree if each prior is rescaled.
    for marginalize, gaussian in [(None, False), ("all", False), ("all", True)]:
        values = []
        for mode, field in [("intrinsic", "intrinsic_epsilon"), ("intrinsic_mass_scaled", "mass_scaled_epsilon")]:
            p = {k: v for k, v in point.items() if k != D and not k.endswith("epsilon")}
            pri = priors.copy()
            for prefix, unit in units.items():
                scale = unit / 1.e-23 if mode == "intrinsic" else 1.
                key = prefix + field
                if gaussian:
                    pri[key] = Quadratures(.02 * scale, name=key)
                else:
                    pri[key] = bilby.core.prior.Uniform(0., .1 * scale, name=key)
                if marginalize is None:
                    p[key] = .03 * scale
                if marginalize or prefix == "sine_gaussian_0_":
                    del p[prefix + "phase_offset"]
            like = JointCBCSGTransient(ifos, generator, pri, sg_mode=mode, sg_marginalize=marginalize)
            values.append(like.log_likelihood_ratio(p))
            draw = like.generate_posterior_sample_from_marginalized_likelihood(p)
            if mode == "intrinsic_mass_scaled":
                for prefix, unit in units.items():
                    assert draw[prefix + "hrss"] * draw[D] / (1000. * unit) == pytest.approx(draw[prefix + field])
        assert values[0] == pytest.approx(values[1], abs=1.e-8)


def test_intrinsic_marginalization_subsets():
    from scipy.special import logsumexp, roots_legendre
    from bilby.gw.likelihood.joint_cbc_sg import D, H, P, JointCBCSGTransient

    ifos, generator, point = _setup()
    amp = "sine_gaussian_0_intrinsic_epsilon"
    point[amp] = point.pop(H) / 1.e-23
    priors = {k: bilby.core.prior.DeltaFunction(v, name=k)
              for k, v in point.items() if k.startswith("sine_gaussian_")}
    priors[D] = bilby.core.prior.Uniform(800, 1200, name=D)
    priors[amp] = bilby.core.prior.LogUniform(1., 5., name=amp)
    priors[P] = bilby.core.prior.Uniform(-np.pi, np.pi, name=P)
    # Independent quadrature in distance, log coefficient and periodic phase.
    # Construct the two complex strains using the physical hrss convention.
    wave = generator.frequency_domain_strain({**{k: v for k, v in point.items() if k != amp}, H: 1.e-23, P: 0.})
    a = c2 = s2 = 0.
    z = b = 0j
    for ifo in ifos:
        c = ifo.get_detector_response(wave.component_polarizations["cbc"], point)
        s = ifo.get_detector_response(wave, point) - c
        a += ifo.inner_product(c).real
        c2 += ifo.optimal_snr_squared(c).real
        s2 += ifo.optimal_snr_squared(s).real
        z += ifo.inner_product(s).conjugate()
        b += ifo.template_template_inner_product(c, s)
    x, w = roots_legendre(64)
    for mode, keys in [
        ("explicit", []), ("distance", [D]), ("phase", [P]), ("amplitude", [amp]),
        ("distance_phase", [D, P]), ("amplitude_phase", [amp, P]),
        ("distance_amplitude", [D, amp]), ("all", [D, amp, P]),
    ]:
        like = JointCBCSGTransient(ifos, generator, priors.copy(), sg_mode="intrinsic", sg_marginalize=mode)
        reduced = {k: v for k, v in point.items() if k not in keys}
        assert like.meta_data["sg_integrated"] == keys
        u = 1000 / (1000 + 200 * x[:, None, None]) if D in keys else 1.
        e = 5**((x[:, None] + 1) / 2) if amp in keys else point[amp]
        phi = np.linspace(-np.pi, np.pi, 128, endpoint=False) if P in keys else point[P]
        v = u * e * np.exp(1j * phi)
        ll = u * a + (v * z).real - .5 * (u**2 * c2 + abs(v)**2 * s2) - u * (v * b).real
        weight = (w[:, None, None] / 2 if D in keys else 1.) * (w[:, None] / 2 if amp in keys else 1.)
        expected = logsumexp(ll, b=weight) - np.log(np.size(phi))
        assert like.log_likelihood_ratio(reduced) == pytest.approx(expected, abs=1.e-8)
        draw = like.generate_posterior_sample_from_marginalized_likelihood(reduced)
        assert all(draw[k] == reduced[k] for k in reduced)
        assert all(priors[k].is_in_prior_range(draw[k]) for k in keys)
        assert draw[H] * draw[D] / 1.e-20 == pytest.approx(draw[amp])

    # A wider uniform prior should change the normalization alone when its
    # additional support is far outside the measurable signal range.
    values = []
    for high in (20., 1000.):
        priors[amp] = bilby.core.prior.Uniform(0., high, name=amp)
        like = JointCBCSGTransient(ifos, generator, priors.copy(), sg_mode="intrinsic", sg_marginalize="all")
        values.append(like.log_likelihood_ratio(reduced) + np.log(high))
        draw = like.generate_posterior_sample_from_marginalized_likelihood(reduced)
        assert 0 < draw[amp] < high
    assert values[0] == pytest.approx(values[1], abs=1.e-6)


def test_joint_intrinsic_overlapping_bursts():
    from pandas import DataFrame
    from scipy.special import logsumexp
    from bilby.gw.likelihood.joint_cbc_sg import D, H, P, JointCBCSGTransient, generate_joint_parameters

    ifos, generator, point = _setup()
    point.pop(H)
    priors = bilby.core.prior.ConditionalPriorDict({D: bilby.core.prior.Uniform(800, 1200, name=D)})
    amp = "sine_gaussian_0_intrinsic_epsilon"
    second = "sine_gaussian_1_intrinsic_epsilon"
    priors[amp] = bilby.core.prior.LogUniform(.1, 4., name=amp)
    priors[second] = bilby.gw.prior.ConditionalUpperBoundedLogUniform(.1, 4., upper_bound_name=amp, name=second)
    for i in range(2):
        prefix = f"sine_gaussian_{i}_"
        for field in ("frequency", "time_offset", "Q"):
            key = prefix + field
            point[key] = point["sine_gaussian_0_" + field] + (i if field == "frequency" else 0)
            priors[key] = bilby.core.prior.DeltaFunction(point[key], name=key)
        priors[prefix + "phase_offset"] = bilby.core.prior.Uniform(-np.pi, np.pi, name=prefix + "phase_offset")
    reduced = {k: v for k, v in point.items() if k not in (P, D)}
    with pytest.raises(ValueError, match="power of two"):
        JointCBCSGTransient(ifos, generator, priors, sg_mode="intrinsic", sg_marginalize="all", sg_points=100)
    like = JointCBCSGTransient(ifos, generator, priors, sg_mode="intrinsic", sg_marginalize="all")
    assert not priors.non_fixed_keys
    nodes, weights = like._sg_nodes
    assert np.all(nodes[second] <= nodes[amp])
    assert np.mean(np.log(nodes[second] / .1) / np.log(40)) == pytest.approx(.25, abs=1.e-4)
    logw, _ = like._multi_integrand(like._network_products(reduced), reduced, like._sg_nodes)
    # Directly evaluate the full detector strain on representative quadrature nodes.
    explicit = bilby.gw.likelihood.GravitationalWaveTransient(ifos, generator)
    for i in (0, 1, 2):
        p = dict(reduced, **{k: x[i] for k, x in nodes.items()})
        phases = np.linspace(-np.pi, np.pi, 128, endpoint=False)
        values = [explicit.log_likelihood_ratio({**p, P: phi}) for phi in phases]
        assert logw[i] - weights[i] == pytest.approx(logsumexp(values) - np.log(len(phases)), abs=1.e-8)
    diag = like.sg_quadrature_diagnostics(reduced)
    assert diag["log_likelihood_ratio"] == like.log_likelihood_ratio(reduced)
    assert 1 < diag["effective_points"] <= like.sg_points
    post = generate_joint_parameters(DataFrame([reduced] * 3), likelihood=like, priors=priors)
    assert np.all(post[second] <= post[amp])
    for k in like.meta_data["sg_integrated"]:
        assert post[k].nunique() == 3 and not priors[k].is_fixed


def test_intrinsic_gaussian_quadratures():
    from scipy.special import logsumexp, roots_hermitenorm
    from bilby.gw.likelihood.joint_cbc_sg import D, H, P, JointCBCSGTransient
    from bilby.gw.prior import Quadratures

    ifos, generator, point = _setup()
    point.pop(H)
    point.pop(P)
    priors = {D: bilby.core.prior.Uniform(800, 1200, name=D)}
    for i, sigma in enumerate((.1, .14)):
        prefix = f"sine_gaussian_{i}_"
        amp = prefix + "intrinsic_epsilon"
        priors[amp] = Quadratures(sigma=sigma, name=amp)
        priors[prefix + "phase_offset"] = bilby.core.prior.Uniform(-np.pi, np.pi, name=prefix + "phase_offset")
        for field, value in dict(frequency=120. + 2 * i, time_offset=.01 + .001 * i, Q=8.).items():
            point[prefix + field] = value
            priors[prefix + field] = bilby.core.prior.DeltaFunction(value, name=prefix + field)
    x = np.array([0., .1, .5, .99])
    np.testing.assert_allclose(priors[amp].cdf(priors[amp].rescale(x)), x)
    assert quad(priors[amp].prob, 0, np.inf)[0] == pytest.approx(1.)
    with pytest.raises(ValueError, match="sigma"):
        Quadratures(0)
    like = JointCBCSGTransient(ifos, generator, priors.copy(), sg_mode="intrinsic", sg_marginalize="amplitude_phase")
    assert like.analytic_quadratures and like.sg_points is None

    # Recover the quadratic log likelihood from direct strain evaluations,
    # independently of the complex Gram matrix and its eigendecomposition.
    explicit = bilby.gw.likelihood.GravitationalWaveTransient(ifos, generator)

    def evaluate(coords):
        p = point.copy()
        for i, (x, y) in enumerate(coords.reshape(2, 2)):
            prefix = f"sine_gaussian_{i}_"
            sigma = priors[prefix + "intrinsic_epsilon"].sigma
            p[prefix + "hrss"] = sigma * np.hypot(x, y) * 1.e-23
            p[prefix + "phase_offset"] = np.arctan2(y, x)
        return explicit.log_likelihood_ratio(p)

    origin = evaluate(np.zeros(4))
    axes = np.eye(4)
    gradient = np.array([(evaluate(a) - evaluate(-a)) / 2 for a in axes])
    hessian = np.array([[evaluate(a + b) - evaluate(a) - evaluate(b) + origin for b in axes] for a in axes])
    x, w = roots_hermitenorm(20)
    coords = np.array(np.meshgrid(*([x] * 4))).reshape(4, -1)
    weights = np.prod(np.meshgrid(*([w / np.sqrt(2 * np.pi)] * 4)), axis=0).ravel()
    values = origin + np.einsum("i,ik->k", gradient, coords)
    values += .5 * np.einsum("ik,ij,jk->k", coords, hessian, coords)
    assert like.log_likelihood_ratio(point) == pytest.approx(logsumexp(values, b=weights), abs=1.e-8)

    # Two coincident Gaussian bursts have the same distribution as a single
    # burst with their variances added, also after distance integration.
    for key in list(point):
        if key.startswith("sine_gaussian_1_"):
            point[key] = point[key.replace("_1_", "_0_")]
    both = JointCBCSGTransient(ifos, generator, priors.copy(), sg_mode="intrinsic", sg_marginalize="all")
    first = {k: v for k, v in priors.items() if not k.startswith("sine_gaussian_1_")}
    key = "sine_gaussian_0_intrinsic_epsilon"
    first[key] = Quadratures(sigma=np.hypot(.1, .14), name=key)
    single = JointCBCSGTransient(ifos, generator, first, sg_mode="intrinsic", sg_marginalize="all")
    reduced = {k: v for k, v in point.items() if k != D}
    one = {k: v for k, v in reduced.items() if not k.startswith("sine_gaussian_1_")}
    assert both.log_likelihood_ratio(reduced) == pytest.approx(single.log_likelihood_ratio(one), abs=1.e-9)
    draw = both.generate_posterior_sample_from_marginalized_likelihood(reduced)
    assert 800 <= draw[D] <= 1200
    assert draw[H] * draw[D] / 1.e-20 == pytest.approx(draw[key])
