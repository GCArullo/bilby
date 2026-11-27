# Which gravitational-wave event could show eccentricity decreasing in time?

The [early-start campaign](early_start_campaign.md) records the replacement runs, equal-SNR cuts for GW190521 and GW231123, and the required eccentric waveform failure diagnostic.

The [production windows and sampler settings](production_windows.md) give the final cuts and reference frequencies for the launched campaign, including the two- and three-window comparisons. The initial screen below records the earlier candidate ranking.

**Start with GW200105_162426.** Use two adjacent windows and put their common boundary about 2.0 s before the peak, near a mean quadrupole frequency of 50 Hz. The original eccentric analysis gives about 24.4 s of inspiral above 20 Hz. At its highest-likelihood retained sample, the native pyEFPE dynamics give eccentricities of 0.147, 0.096, 0.070 and 0.043 at 20, 30, 40 and 60 Hz. Independent eccentric IMR fits recover similar eccentricities at 20 Hz despite different component masses. The event has enough cycles in both windows to define two local eccentricities. The limiting factor is the small eccentric imprint left in the late data. [Original eccentric analysis](https://arxiv.org/abs/2503.15393) · [Frequency evolution with overlapping lower cutoffs](https://arxiv.org/abs/2509.26152) · [Maximum-likelihood rows and native evolution](nsbh.md)

**GW200129_065458 is the loud BBH alternative.** Its optimal network SNR is 26.6. The best split leaves just over two radial cycles before the fiducial inspiral cutoff in the late window. The result would have to survive different treatments of the Livingston glitch and simultaneous freedom in precession and eccentricity. **GW231224_024321** is the longer BBH alternative, with almost 6 s above 20 Hz and milder full-event evidence. GW230706_104333 is competitive at its peak-likelihood sample. At more typical posterior eccentricities its forecast weakens appreciably. GW190521 and GW231123 have too little inspiral at the relevant solutions to measure two local orbital eccentricities. [Generic-spin BBH analysis](https://arxiv.org/abs/2609.01568) · [O4a candidates](https://arxiv.org/abs/2603.29019) · [Bound and unbound signals](https://arxiv.org/abs/2605.28716)

| Candidate | Approx. signal from 20 Hz to peak or inspiral endpoint | Full analysis frame relative to peak | Proposed boundary | Approx. network SNR early / late |
|---|---:|---|---|---:|
| GW200105 | 24.4 s | −30 to +2 s | −2.03 s, 51 Hz | 7.7 / 12.1 |
| GW200129 | 0.64 s | −6 to +2 s | −0.198 s, 29 Hz | 5.6 / 26.0 |
| GW231224 | 5.85 s | −30 to +2 s | −0.335 s, 58 Hz | 6.9 / 10.1 |
| GW230706 | 1.98 s | −14 to +2 s | −0.148 s, 54 Hz | 5.5 / 8.0 |

The pilot would fit one independent eccentricity and radial phase per window. For GW200105 report eccentricity near 30 Hz in the first window and 65 Hz in the second. Give both eccentricities comparable local priors and compute the posterior of their difference. A common eccentricity transported from 20 Hz to both references would impose the evolution under test. Share binary properties where appropriate, align boundaries to detector arrival times, and use one joint noise likelihood on the entire frame. Test the fixed cuts first with eccentric and circular injections in event-like noise. The screening calculation gives an early–late difference comparable to one estimated standard deviation. Three windows lower the weakest-window score further. No calibrated detection probability or new event posterior is claimed. [Cut search and results](windows.md)

## Cost and readiness

The TD branch already supports the Gohberg–Semencul Toeplitz solver via `likelihood_method="gohberg-semencul"` or `"gs"`. It accelerates the covariance operation. The Gaussian time-band setting by itself still uses a shared waveform parameter set. Two local parameter sets and an assembled full-frame residual are needed for the joint likelihood. The published Virgo PSD also requires explicit handling of line-mask bins. A direct check of the raw Livingston PSD gave relative agreement of 2.8 × 10⁻¹⁴ between the solver and the full-frame FFT quadratic. An exact masked Fourier quadratic on the assembled residual is available when adopting the same finite-frame, circulant noise model as the FFT.

At GW200105 masses, one warm evaluation of two pyEFPE waveforms and the two-detector 32 s noise quadratic took a median 53.6 ms on an Apple M4. One million paired evaluations cost about 14.9 core-hours, or 56 minutes at 16 effective workers. Ten million cost about 9.3 hours at that throughput. These are kernel budgets; reach the sampling stopping criterion and measure actual parallel efficiency to obtain the wall time of a converged run. Six-mode v5 EOB at the proposed boundaries costs 13.2 hours per million evaluations on 16 effective workers for GW200105, 1.8 hours for GW200129, 10.8 hours for GW231224 and 3.8 hours for GW230706. These EOB budgets cover waveform generation. [Timing measurements, covariance checks and published run sizes](runtime.md)

## Scope and stage results

| Stage | Result |
|---|---|
| Candidate and release selection | 23 distinct events including historical upper-limit controls. The main table has 20 highest-likelihood samples from a common aligned-spin SEOBNRv6EHM release, two earlier joint eccentric samples, and one historical control with an extrinsically marginalized maximum. The O4a, O1–O3, generic-spin, glitch-treatment and pyEFPE comparisons use independent author releases. [BBH review](bbh.md) · [Low-mass review](nsbh.md) · [Catalog with row IDs and conventions](candidate_catalog.csv) |
| Frequency and eccentricity tracks | Orbit-averaged quadrupole frequency and model eccentricity. Native pyEFPE and SEOBNRv5EHM tracks are available for their own samples. The v6EHM generator was unavailable in the checked public software. Its rows use v5EHM dynamics as a proxy where valid, with quadrupole Peters evolution to a Schwarzschild ISCO as an independent approximation. Rejected v5 initial conditions are recorded. Horizontal axes end at the EOB amplitude peak, pyEFPE inspiral termination, or Peters ISCO as applicable. [Shortlist figure](shortlist_tracks.pdf) · [All-event track atlas](frequency_tracks_all_events.pdf) · [Eccentricity and frequency versus time, with the proposed windows for all 23 events](eccentricity_evolution_all_events.pdf) |
| Time windows | Screen the available orbits, then enumerate two- and three-window cuts for the six viable or borderline common-release candidates. Use event PSDs, test both equal-duration and equal-SNR splits, compare independent waveform fits, and test representative posterior rows. The boundary always partitions the full strain frame. [Criterion and alternatives](windows.md) |
| Runtime | Benchmarked waveform generation, covariance setup, repeated noise quadratics, a two-detector paired evaluation and an independent calculation with the event PSD. [Branch and computational budget](runtime.md) |

The complete companion archive contains the extracted likelihood rows, detector PSDs, compressed tracks, split designs, sensitivity checks, timing records and scripts. The original large posterior files can be obtained from the linked releases. The forecast uses optimal-template SNR and leading eccentric harmonics. The event data have not been used to fit eccentricities in the proposed windows.

## Reproducing the numerical tables from the archive

From the extracted archive directory, make the TD checkout and its scientific dependencies available to Python. The waveform checks used pyseobnr 0.3.6, LALSuite 7.26.1, NumPy 2.2.6 and SciPy 1.14.0. Use one numerical-library thread for comparable timing, and writable Matplotlib and Numba cache directories. The native pyEFPE revision and timing setup are recorded in the low-mass and runtime reports.

```sh
python make_tracks.py
python native_tracks.py
python design_windows.py GW200105 GW200129 GW200208 GW230706 GW231114 GW231224
python other_models.py GW200105 GW200129 GW230706 GW230712 GW231114 GW231224
python o4_psd_check.py
python catalog.py
python figures.py
```

The parameter row IDs and maximum definitions are supplied in the archive so the forecast can be reconstructed without downloading all posterior draws. Repeating the posterior-quantile checks with `sample_sensitivity.py` requires the full v6EHM posterior files. The two full-frame event covariance checks and the paired pyEFPE timing use the TD branch. [Common v6EHM data](https://zenodo.org/records/22670485) · [O4a eccentric data](https://zenodo.org/records/21221337) · [RIFT evaluations](https://zenodo.org/records/20386916) · [GW200105 reduced data](https://zenodo.org/records/18485978)
