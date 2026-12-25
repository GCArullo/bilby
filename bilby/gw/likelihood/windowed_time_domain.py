"""Time-local noise models for raw or whitened detector strain and Gaussian excision."""

import numpy as np
from scipy.fft import irfft, rfft
from scipy.linalg import cho_solve, cholesky, matmul_toeplitz, toeplitz
from scipy.special import k1e

from ...core.prior import PriorDict
from .time_domain import (
    _LOG_2PI,
    TimeDomainGravitationalWaveTransient,
    _GohbergSemenculToeplitzInverse,
    _factorized_noise_log_evidence_by_quadrature,
    _hyperbolic_log_likelihood_from_inner_product,
)


_WINDOW_PARAMETERS = {
    "hyperbolic": ("alpha", "delta"),
    "gaussian": ("sigma",),
    "conditional_hyperbolic": ("alpha", "delta"),
    "conditional_gaussian": ("sigma",),
    "excise_before_whitening": (),
    "excise_after_whitening": (),
}


def _window_slice(interval, interferometer):
    bounds = np.asarray(interval, dtype=float)
    if bounds.shape != (2,) or not 0 <= bounds[0] < bounds[1] <= interferometer.duration:
        raise ValueError("time_window must satisfy 0 <= start < end <= duration")
    # Use offsets to avoid subtracting two large GPS times near a sample boundary.
    times = np.arange(len(interferometer.time_array)) / interferometer.sampling_frequency
    start, stop = np.searchsorted(times, bounds)
    if start == stop:
        raise ValueError("time_window must contain at least one sample")
    return slice(int(start), int(stop))


def _hyperbolic_log_density_sum(z, alpha, delta):
    # k1e(k) = exp(k) K_1(k). Rationalise sqrt(delta**2 + z**2) - delta
    # to keep the Gaussian limit accurate even when alpha and delta are large.
    k = alpha * delta
    if not np.isfinite(k) or k <= 0:
        return -np.inf
    shift = z**2 / (np.hypot(delta, z) + delta)
    return -alpha * np.sum(shift) - len(z) * (np.log(2 * delta) + np.log(k1e(k)))


class _WindowedDetector:
    """Linear transform and parameter-independent terms for one detector."""

    def __init__(self, interferometer, psd, window, mode):
        self.window = window
        self.size = len(interferometer.time_array)
        self.rate = interferometer.sampling_frequency
        if self.size % 2:
            raise ValueError("Bilby's DC-to-Nyquist frequency grid requires an even number of time samples")
        # The periodic covariance has eigenvalues fs*S/2. Count each conjugate
        # pair twice and the real modes (DC and Nyquist) once.
        eigenvalues = self.rate * psd / 2
        self.conditional = mode.startswith("conditional_")
        if self.conditional:
            self.precision = 1 / eigenvalues
        else:
            self.whitener = 1 / np.sqrt(eigenvalues)
        logs = np.log(eigenvalues)
        logdet = 2 * np.sum(logs) - logs[0] - logs[-1]

        count = window.stop - window.start
        self.hole_factor = None
        self.gap_inverse = None
        if count and (self.conditional or mode == "excise_before_whitening"):
            # A contiguous hole gives a Toeplitz block of the full precision Q.
            first_column = irfft(1 / eigenvalues, n=self.size)[:count]
            # det(C_out) = det(C) det(Q_gap). With the conditional density
            # included, det(Q_gap^-1) cancels the second determinant.
            if self.conditional:
                # The conditional block can span seconds. Store only its
                # normalised Toeplitz column and the inverse FFT kernels.
                self.gap_scale = first_column[0]
                self.gap_inverse = _GohbergSemenculToeplitzInverse.from_acf(first_column / self.gap_scale)
            else:
                self.hole_factor = cholesky(toeplitz(first_column), lower=True)
                logdet += 2 * np.log(np.diag(self.hole_factor)).sum()
        elif count and mode == "excise_after_whitening":
            # The observed variables here are the retained white coordinates.
            logdet = 0.0

        self.log_normalisation = -0.5 * ((self.size - count) * _LOG_2PI + logdet)
        strain = np.asarray(interferometer.strain_data.unmasked_time_domain_strain, dtype=float)
        self.data = strain.copy() if self.conditional else self.whiten(strain)

    def conditional_terms(self, residual):
        """Gaussian exterior including the conditional Jacobian, and gap quadratic."""
        # Set the raw gap to zero to compute the Gaussian prediction from both sides.
        outside = residual.copy()
        outside[self.window] = 0
        weighted = irfft(rfft(outside) * self.precision, n=self.size)
        gap_power = 0.
        if self.gap_inverse is not None:
            rhs = weighted[self.window]
            mean = -self.gap_inverse.matvec(rhs) / self.gap_scale
            # Evaluate the completed exterior to avoid subtracting two
            # large powers when the PSD has strong low-frequency noise.
            outside[self.window] = mean
            weighted = irfft(rfft(outside) * self.precision, n=self.size)
            error = residual[self.window] - mean
            gap_power = self.gap_scale * np.dot(error, matmul_toeplitz(self.gap_inverse.acf, error))
        power = np.dot(outside, weighted)
        return self.log_normalisation - 0.5 * power, gap_power

    def whiten(self, strain):
        if self.hole_factor is not None:
            # Solve (Q x)_hole = 0 for the missing values. Zeroing them first
            # prevents a large glitch from entering even the initial FFT.
            strain = strain.copy()
            strain[self.window] = 0
            weighted = irfft(rfft(strain) * self.whitener**2, n=self.size)
            strain[self.window] = -cho_solve((self.hole_factor, True), weighted[self.window])
        return irfft(rfft(strain) * self.whitener, n=self.size)

    def whiten_response(self, response):
        # Bilby's frequency-domain strains are rfft(h) / fs.
        if self.hole_factor is not None:
            return self.whiten(irfft(response, n=self.size) * self.rate)
        return irfft(response * self.whitener, n=self.size) * self.rate

    def gaussian_background(self, residual):
        if self.hole_factor is not None:
            # The norm of the filled, whitened vector equals r_K.T C_KK^-1 r_K.
            power = np.dot(residual, residual)
        else:
            left = residual[:self.window.start]
            right = residual[self.window.stop:]
            power = np.dot(left, left) + np.dot(right, right)
        return self.log_normalisation - 0.5 * power


class WindowedTimeDomainGravitationalWaveTransient(TimeDomainGravitationalWaveTransient):
    """Use a local noise density or excise one fixed interval in each detector.

    ``time_window`` is a half-open [start, end) pair in seconds relative to
    the start of the segment, or a mapping such as ``{"L1": [2.75, 3.0]}``.
    Unlisted detectors and all samples outside the window use Gaussian noise.

    ``window_mode`` selects the treatment of the marked interval:

    * ``hyperbolic``: independent symmetric scalar factors sharing one
      sampled pair. Supply free priors for both ``alpha`` and ``delta``.
    * ``gaussian``: a common standard deviation ``sigma`` in whitened units.
      Set ``infer_sigma=True`` to sample it.
    * ``conditional_hyperbolic``: one multivariate hyperbolic density per
      raw interval, with free ``alpha`` and ``delta``. The Gaussian exterior
      predicts the conditional mean using samples on both sides.
    * ``conditional_gaussian``: the same raw split with conditional covariance
      scaled by ``sigma**2``. At unit scale this recovers the full Gaussian.
    * ``excise_before_whitening``: marginalise the missing strain samples
      by inpainting both data and waveform with the same precision block.
    * ``excise_after_whitening``: omit the selected whitened samples. This
      gives a density on retained white coordinates. A raw glitch can leak
      outside the window during whitening.

    All marked samples and detectors share the noise parameters. Use the full
    likelihood when sampling them. For excision, compare signal and noise
    evidences only on the same retained data in the same coordinates.

    The fixed, periodic covariance uses the TD finite PSD convention, with
    finite suppression also at notches. Hard Fourier masks would correlate
    the whitened samples. Supply the original strain to excise a raw glitch:
    any filtering already applied upstream is part of the input. Use an even
    number of samples. The data and PSD are cached at construction. Rebuild
    after changing either.
    """

    def __init__(
        self,
        interferometers,
        waveform_generator,
        time_window,
        window_mode="hyperbolic",
        sigma=1.0,
        infer_sigma=False,
        prefer_time_domain_waveform=False,
        time_marginalization=False,
        distance_marginalization=False,
        phase_marginalization=False,
        calibration_marginalization=False,
        priors=None,
        jitter_time=True,
        reference_frame="sky",
        time_reference="geocenter",
    ):
        if window_mode not in _WINDOW_PARAMETERS:
            raise ValueError(f"window_mode must be one of {tuple(_WINDOW_PARAMETERS)}")
        self._density = window_mode.removeprefix("conditional_")
        if infer_sigma and self._density != "gaussian":
            raise ValueError("Only a Gaussian window can infer sigma")
        self.window_mode = window_mode
        self._sampled_keys = list(_WINDOW_PARAMETERS[window_mode])
        if self._density == "gaussian":
            self.sigma = float(sigma)
            if not np.isfinite(self.sigma) or self.sigma <= 0:
                raise ValueError("Window sigma must be positive and finite")
            if not infer_sigma:
                self._sampled_keys = []
        if self._density == "hyperbolic" and priors is not None:
            self._noise_priors(priors)

        detectors = {ifo.name for ifo in interferometers}
        if not isinstance(time_window, dict):
            time_window = {name: time_window for name in detectors}
        if not time_window or not set(time_window).issubset(detectors):
            raise ValueError("time_window must select known detectors")
        self.time_window = {
            name: np.asarray(interval, dtype=float).tolist()
            for name, interval in time_window.items()
        }
        super().__init__(
            interferometers=interferometers,
            waveform_generator=waveform_generator,
            prefer_time_domain_waveform=prefer_time_domain_waveform,
            time_marginalization=time_marginalization,
            distance_marginalization=distance_marginalization,
            phase_marginalization=phase_marginalization,
            calibration_marginalization=calibration_marginalization,
            priors=priors,
            jitter_time=jitter_time,
            reference_frame=reference_frame,
            time_reference=time_reference,
        )
        self.likelihood_method = "fft"

    @property
    def meta_data(self):
        meta_data = super().meta_data
        meta_data.update(time_window=self.time_window, window_mode=self.window_mode)
        if self._density == "gaussian":
            meta_data.update(sigma=self.sigma, infer_sigma="sigma" in self._sampled_keys)
        return meta_data

    @property
    def noise_parameter_keys(self):
        return self._sampled_keys.copy()

    def _build_detector_likelihood_caches(self):
        caches = {}
        for ifo in self.interferometers:
            window = slice(0, 0)
            if ifo.name in self.time_window:
                window = _window_slice(self.time_window[ifo.name], ifo)
                if self.window_mode.startswith("excise") and window.stop - window.start == len(ifo.time_array):
                    raise ValueError("Excision must retain at least one sample per detector")
            psd = self._build_finite_psd_array(ifo)
            mask = np.asarray(ifo.frequency_mask)
            psd[~mask] = 10.0 * np.max(psd[mask])
            caches[ifo.name] = _WindowedDetector(ifo, psd, window, self.window_mode)
        return caches

    def _data_time_domain(self, interferometer):
        return self._detector_likelihood_caches[interferometer.name].data

    def _signal_time_domain(self, interferometer, waveform_polarizations, parameters):
        response = self._detector_response_frequency_domain(
            waveform_polarizations, interferometer, parameters
        )
        cache = self._detector_likelihood_caches[interferometer.name]
        if cache.conditional:
            return irfft(response, n=cache.size) * cache.rate
        return cache.whiten_response(response)

    def _window_parameters(self, parameters):
        if self._density == "gaussian":
            sigma = parameters.get("sigma", self.sigma) if self._sampled_keys else self.sigma
            return dict(sigma=float(sigma))
        return {key: float(parameters.get(key, np.nan)) for key in self._sampled_keys}

    def _validate_active_noise_parameters(self, parameters):
        values = self._window_parameters(parameters)
        return all(np.isfinite(value) and value > 0 for value in values.values())

    def _window_log_likelihood(self, z, parameters):
        values = self._window_parameters(parameters)
        if self._density == "hyperbolic":
            return _hyperbolic_log_density_sum(z, **values)
        sigma = values["sigma"]
        return -0.5 * np.sum((z / sigma)**2) - len(z) * (np.log(sigma) + 0.5 * _LOG_2PI)

    def _conditional_log_density(self, power, count, parameters):
        # The determinant is already included in the detector normalisation.
        values = self._window_parameters(parameters)
        if self._density == "hyperbolic":
            return _hyperbolic_log_likelihood_from_inner_product(power, 0., count, **values)
        sigma = values["sigma"]
        return -0.5 * power / sigma**2 - count * (np.log(sigma) + 0.5 * _LOG_2PI)

    def _compute_detector_log_likelihood(self, interferometer, residuals, parameters):
        cache = self._detector_likelihood_caches[interferometer.name]
        if cache.conditional:
            log_l, power = cache.conditional_terms(residuals)
            if cache.gap_inverse is not None:
                if not self._validate_active_noise_parameters(parameters):
                    return -np.inf
                log_l += self._conditional_log_density(power, cache.window.stop - cache.window.start, parameters)
            return float(log_l)
        log_l = cache.gaussian_background(residuals)
        if _WINDOW_PARAMETERS[self.window_mode] and interferometer.name in self.time_window:
            if not self._validate_active_noise_parameters(parameters):
                return -np.inf
            log_l += self._window_log_likelihood(residuals[cache.window], parameters)
        return float(log_l)

    def noise_log_likelihood(self):
        # Bilby requests a parameter-free value for its startup log.
        if self._density == "hyperbolic":
            return np.nan
        return super().noise_log_likelihood()

    def _noise_priors(self, priors):
        noise_priors = PriorDict({key: priors[key] for key in self._sampled_keys if key in priors})
        if self._density == "hyperbolic" and set(noise_priors.non_fixed_keys) != set(self._sampled_keys):
            raise ValueError("A hyperbolic window requires free priors for both alpha and delta")
        return noise_priors

    def noise_log_evidence(self, priors=None, sampler=None, result=None, npool=1):
        """Integrate the shared noise prior once over all marked samples."""
        if not self._sampled_keys:
            return self.noise_log_likelihood()
        noise_priors = self._noise_priors(priors or {})
        parameters = {key: noise_priors[key].peak for key in noise_priors.fixed_keys}
        if not noise_priors.non_fixed_keys:
            return self._noise_log_likelihood_from_parameters(parameters)

        caches = self._detector_likelihood_caches.values()
        blocks = []
        if self.window_mode.startswith("conditional_"):
            background = 0.
            for cache in caches:
                outside, power = cache.conditional_terms(cache.data)
                background += outside
                if cache.gap_inverse is not None:
                    blocks.append((power, cache.window.stop - cache.window.start))
            if self.window_mode == "conditional_gaussian":
                # Centre the quadrature exponent on the exact shared scale MLE.
                # The narrow peak can lie far above every coarse reference point.
                total_power, count = np.sum(blocks, axis=0)
                parameters["sigma"] = np.sqrt(total_power / count)
        else:
            background = sum(cache.gaussian_background(cache.data) for cache in caches)
            marked = np.concatenate([cache.data[cache.window] for cache in caches])

        def window_log_likelihood(block, params):
            if not self._validate_active_noise_parameters(params):
                return -np.inf
            if blocks:
                return sum(self._conditional_log_density(power, count, params) for power, count in blocks)
            return self._window_log_likelihood(marked, params)

        return float(background + _factorized_noise_log_evidence_by_quadrature(
            blocks=[dict(keys=self._sampled_keys)],
            noise_priors=noise_priors,
            base_parameters=parameters,
            block_log_likelihood=window_log_likelihood,
            epsabs=0.0,
            epsrel=1e-8,
            limit=200,
            error_label="Windowed time-domain",
        ))
