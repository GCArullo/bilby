"""Independent small-matrix checks for the windowed time-domain likelihood."""

import unittest

import numpy as np
from scipy.integrate import quad
from scipy.stats import genhyperbolic, multivariate_normal, norm

import bilby


def tone(frequency_array, amplitude):
    return dict(plus=amplitude * (frequency_array == 2.0))


class TestWindowedTimeDomain(unittest.TestCase):
    def setUp(self):
        self.parameters = dict(amplitude=0.7, geocent_time=100.1, ra=1.1, dec=-0.7, psi=0.4)
        self.waveform = bilby.gw.WaveformGenerator(
            duration=1, sampling_frequency=16, start_time=100,
            frequency_domain_source_model=tone,
            parameter_conversion=bilby.gw.conversion.identity_map_conversion,
        )
        self.ifos = bilby.gw.detector.InterferometerList(["L1", "H1"])
        self.mask = (np.arange(16) >= 4) & (np.arange(16) < 8)
        self.data = np.random.default_rng(42).normal(size=16)
        # A periodic covariance with neighbour correlations, including across the seam.
        eye = np.eye(16)
        self.cov = 2 * eye + 0.6 * (np.roll(eye, 1, axis=0) + np.roll(eye, -1, axis=0))
        values, vectors = np.linalg.eigh(self.cov)
        self.whitener = np.dot(vectors / np.sqrt(values), vectors.T)
        for ifo in self.ifos:
            ifo.strain_data.set_from_time_domain_strain(
                self.data.copy(), sampling_frequency=16, duration=1, start_time=100,
            )
            ifo.minimum_frequency = 0
            ifo.strain_data.roll_off = 0
            ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(
                frequency_array=ifo.frequency_array,
                psd_array=(2 + 1.2 * np.cos(2 * np.pi * ifo.frequency_array / 16)) / 8,
            )

    def likelihood(self, mode, window=(0.25, 0.5), **kwargs):
        return bilby.gw.likelihood.WindowedTimeDomainGravitationalWaveTransient(
            interferometers=self.ifos, waveform_generator=self.waveform,
            time_window=window, window_mode=mode, **kwargs,
        )

    def residual(self, ifo):
        polarizations = tone(ifo.frequency_array, self.parameters["amplitude"])
        response = ifo.get_detector_response(polarizations, self.parameters)
        return self.data - 16 * np.fft.irfft(response)

    def test_hyperbolic_window_and_unmarked_detector(self):
        likelihood = self.likelihood("hyperbolic", {"L1": [0.25, 0.5]})
        params = dict(self.parameters, alpha=0.3, delta=0.4)
        self.assertEqual(likelihood.noise_parameter_keys, ["alpha", "delta"])
        z = self.whitener.dot(self.residual(self.ifos[0]))
        expected = np.linalg.slogdet(self.whitener)[1] + norm.logpdf(z[~self.mask]).sum()
        expected += genhyperbolic.logpdf(z[self.mask], p=1, a=0.12, b=0, scale=0.4).sum()
        expected += multivariate_normal.logpdf(self.residual(self.ifos[1]), cov=self.cov)
        self.assertAlmostEqual(likelihood.log_likelihood(params), expected)
        ratio = expected - likelihood.log_likelihood(dict(params, amplitude=0))
        per_detector = likelihood.compute_per_detector_log_likelihood(params)
        self.assertAlmostEqual(likelihood.log_likelihood_ratio(params), ratio)
        self.assertAlmostEqual(sum(per_detector[f"{ifo.name}_log_likelihood"] for ifo in self.ifos), ratio)

    def test_hyperbolic_requires_both_noise_parameters(self):
        with self.assertRaisesRegex(ValueError, "free priors"):
            self.likelihood("hyperbolic", priors=dict(alpha=0.3, delta=0.4))
        likelihood = self.likelihood("hyperbolic")
        self.assertEqual(likelihood.log_likelihood(self.parameters), -np.inf)
        with self.assertRaisesRegex(ValueError, "free priors"):
            likelihood.noise_log_evidence(priors=dict(alpha=bilby.core.prior.Uniform(0.1, 1)))

    def test_unit_scale_and_hyperbolic_gaussian_limit(self):
        expected = sum(
            multivariate_normal.logpdf(self.residual(ifo), cov=self.cov)
            for ifo in self.ifos
        )
        gaussian = self.likelihood("gaussian", sigma=1)
        hyperbolic = self.likelihood("hyperbolic")
        params = dict(self.parameters, alpha=1e9, delta=1e9)
        self.assertAlmostEqual(gaussian.log_likelihood(self.parameters), expected)
        self.assertAlmostEqual(hyperbolic.log_likelihood(params), expected)

    def test_gaussian_window_integrates_one_shared_scale(self):
        likelihood = self.likelihood("gaussian", infer_sigma=True)
        self.assertTrue(likelihood.has_parameter_dependent_noise_likelihood(["sigma"]))
        z = self.whitener.dot(self.data)
        outside = np.linalg.slogdet(self.whitener)[1] + norm.logpdf(z[~self.mask]).sum()

        def density(sigma):
            return np.exp(2 * norm.logpdf(z[self.mask], scale=sigma).sum())

        prior = bilby.core.prior.Uniform(1, 2)
        expected = 2 * outside + np.log(quad(density, 1, 2)[0])
        self.assertAlmostEqual(likelihood.noise_log_evidence(priors=dict(sigma=prior)), expected)

    def test_conditional_window_given_both_sides(self):
        window = {"L1": [0.25, 0.5]}
        gaussian = self.likelihood("conditional_gaussian", window, infer_sigma=True)
        hyperbolic = self.likelihood("conditional_hyperbolic", window)
        precision = np.linalg.inv(self.cov)
        lower = np.linalg.cholesky(precision[np.ix_(self.mask, self.mask)])
        outside = self.cov[np.ix_(~self.mask, ~self.mask)]

        def conditional(residual):
            marginal = multivariate_normal.logpdf(residual[~self.mask], cov=outside)
            z = np.linalg.solve(lower, precision.dot(residual)[self.mask])
            return marginal + np.log(np.diag(lower)).sum(), z

        l1, h1 = map(self.residual, self.ifos)
        h1_logp = multivariate_normal.logpdf(h1, cov=self.cov)
        full = h1_logp + multivariate_normal.logpdf(l1, cov=self.cov)
        self.assertAlmostEqual(gaussian.log_likelihood(dict(self.parameters, sigma=1)), full)
        base, z = conditional(l1)
        expected = h1_logp + base + norm.logpdf(z, scale=2).sum()
        self.assertAlmostEqual(gaussian.log_likelihood(dict(self.parameters, sigma=2)), expected)
        # Integrate the radial density using the surface area of the unit 3-sphere.
        alpha, delta = 0.3, 0.4
        volume = 2 * np.pi**2 * quad(lambda r: r**3 * np.exp(-alpha * np.hypot(delta, r)), 0, np.inf)[0]
        expected = h1_logp + base - alpha * np.sqrt(delta**2 + z.dot(z)) - np.log(volume)
        self.assertAlmostEqual(hyperbolic.log_likelihood(dict(self.parameters, alpha=alpha, delta=delta)), expected)

        base, z = conditional(self.data)
        prior = bilby.core.prior.Uniform(1, 2)
        integral = quad(lambda sigma: np.exp(norm.logpdf(z, scale=sigma).sum()), 1, 2)[0]
        expected = multivariate_normal.logpdf(self.data, cov=self.cov) + base + np.log(integral)
        self.assertAlmostEqual(gaussian.noise_log_evidence(priors=dict(sigma=prior)), expected)

    def test_before_whitening_matches_gaussian_marginal(self):
        retained = ~self.mask
        cov = self.cov[np.ix_(retained, retained)]
        expected = sum(
            multivariate_normal.logpdf(self.residual(ifo)[retained], cov=cov)
            for ifo in self.ifos
        )
        likelihood = self.likelihood("excise_before_whitening")
        self.assertAlmostEqual(likelihood.log_likelihood(self.parameters), expected)

    def test_raw_glitch_cannot_leak_through_frequency_selection(self):
        for ifo in self.ifos:
            ifo.minimum_frequency = 1
        before = self.likelihood("excise_before_whitening").noise_log_likelihood()
        glitched = self.data + 1e6 * self.mask
        self.ifos[0].strain_data.set_from_time_domain_strain(
            glitched, sampling_frequency=16, duration=1, start_time=100,
        )
        self.ifos[1].frequency_domain_strain = np.fft.rfft(glitched) / 16
        # Force a cached, high-passed public time series with leakage outside the hole.
        self.assertGreater(np.max(np.abs(self.ifos[1].time_domain_strain[~self.mask])), 1e5)
        after = self.likelihood("excise_before_whitening").noise_log_likelihood()
        self.assertAlmostEqual(before, after)

    def test_after_whitening_keeps_only_unmarked_coordinates(self):
        expected = sum(
            norm.logpdf(self.whitener.dot(self.residual(ifo))[~self.mask]).sum()
            for ifo in self.ifos
        )
        likelihood = self.likelihood("excise_after_whitening")
        self.assertAlmostEqual(likelihood.log_likelihood(self.parameters), expected)
        for ifo in self.ifos:
            ifo.power_spectral_density.psd_array = np.ones(9) / 8
        before = self.likelihood("excise_before_whitening")
        after = self.likelihood("excise_after_whitening")
        self.assertAlmostEqual(before.log_likelihood(self.parameters), after.log_likelihood(self.parameters))

    def test_invalid_windows(self):
        for window in ([-0.1, 0.5], [0.5, 0.5], [0.501, 0.515], [0.9, 1.1], {"V1": [0, 0.25]}):
            with self.subTest(window=window), self.assertRaises(ValueError):
                self.likelihood("gaussian", window)
