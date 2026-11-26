# Eccentricity in independent detector-time windows

Use the published event strain, PSDs and parameter priors for each waveform family. Each fit samples its own eccentricity and radial phase at an orbit-averaged reference frequency inside the window. The executable entry point is `examples/gw_examples/production_configs/eccentric_windows/sample_window.py`. Each likelihood uses only that window's measured samples, with a detector arrival time fixed in advance from the released maximum-likelihood sky position. Sky, time, spins, masses and calibration remain free as specified in the corresponding publication. The bounds below use seconds relative to the fiducial geocentric waveform peak. The file `windows.json` specifies the exact cuts and reference frequencies.

| Event | Selected frame | Two-window cut | Three-window cuts | Retained network SNR squared |
|---|---|---:|---|---:|
| GW200129_065458 | −3 to +0.25 | −0.1905 | Insufficient inspiral cycles | 99.92% |
| GW200105_162426 | −26 to +0.25 | −6.3793 | −6.3793, −2.9551 | 99.98% |
| GW230706_104333 | −8 to +0.25 | −0.3532 | −0.3532, −0.1061 | 99.63% |
| GW231224_024321 | −20 to +0.25 | −1.1623 | −1.1623, −0.4889 | 99.38% |

Only the low-power intervals outside these frames are excluded. The published buffer bounds were −6 to +2 s for GW200129, −30 to +2 s for GW200105 and GW231224, and −14 to +2 s for GW230706. Each sample-aligned split assigns every sample in the selected frame exactly once. Two- and three-window designs share the same first window and local reference exactly. Use that posterior in both plots. The expected eccentric residual SNR of the weakest window in the three-window designs is 1.22, 0.98 and 1.24 for GW200105, GW230706 and GW231224. Upper limits in individual windows are plausible.

The retention test used the common released eccentric SEOBNRv6EHM optimum, with SEOBNRv5EHM polarizations, the detector-specific PSDs and frequency ranges, and the production first-difference PSD. It compares the optimal quadratic in the cropped frame against the original one before the internal splits. The figures are forecasts at a single parameter point.

## Data and covariance

The O4a events use public 16384 Hz GWOSC strain. For GW200129 use gwsubtract Livingston strain P1800169 v4 with the corresponding H1 and V1 public frames. For GW200105 use deglitched Livingston and Virgo from the discovery release. Resample with LAL before assigning detector-time samples. Use the published O3/O4 event PSDs or the native pyEFPE event PSDs. The analysis directory records the source files, clocks, priors, and exact band limits. [O4a release](https://gwosc.org/GWTC-4.0/) · [GW200105 frames and PSDs](https://dcc.ligo.org/LIGO-P2100143/public) · [GW200129 cleaned Livingston data](https://zenodo.org/records/5546680)

Each window supplies its own consecutive first differences. Every strain sample enters at least one difference. This removes one unmeasured constant level per detector per window. Multiply the one-sided PSD by the matching squared transfer function, $4\sin^2(\pi f/f_s)$. Fill out-of-band frequencies, invalid bins and notch placeholders with a finite PSD. Cap lines at the same ceiling of $10^7$ times the smallest retained in-band differenced PSD. Invert the principal Toeplitz covariance of these differences with the TD branch's Gohberg–Semencul implementation. Validate the spectral condition bound and the relative residual of an independent covariance-times-inverse product for each detector and window. The sampler uses the log likelihood ratio relative to noise in that window. Distance marginalization uses the published distance prior. When the published analysis marginalizes over time, sample its original physical time prior explicitly in the truncated likelihood.

## Production setup

Each run uses ordinary Bilby Dynesty. The two live-point settings differ only in `nlive`, apart from independent random seeds. The corresponding full- and half-budget fits use the same chain count and `maxmcmc`. The original aligned-spin GW200105 publication used an MPI sampler. The campaign uses ordinary Bilby per the requested engine while retaining the specified Dynesty settings. The full source snapshot, calibration priors, model, sampler arguments, validation records, and job IDs are stored with each campaign on CIT. [Aligned-spin PE and methods](https://arxiv.org/abs/2605.28716) · [GW200105 pyEFPE analysis](https://arxiv.org/abs/2503.15393)


| Model and event | Local windows | Full / half live points | Independent chains per setting | Workers per chain |
|---|---:|---:|---:|---:|
| SEOBNRv5EHM and Dalí, GW200105 | 4 per model | 1,000 / 500 | 2 | 32 |
| SEOBNRv5EHM and Dalí, GW200129 | 2 per model | 1,000 / 500 | 2 | 64 |
| SEOBNRv5EHM and Dalí, GW230706 and GW231224 | 4 per event and model | 1,000 / 500 | 2 | 64 |
| pyEFPE, GW200105 | 4 | 2,000 / 1,000 | 3 | 64 |
| pyEFPE, GW231224 | 2 | 1,000 / 500 | 2 | 64 |

All runs use `maxmcmc=5000` and `naccept=60`. The released aligned-spin configurations supply the common baseline for both IMR backends. The two aligned-spin chains for GW200105 follow the public v6 result. The v5-specific chain count could not be independently verified. Each of its ordinary Bilby chains uses 32 workers on a single node. The original v5 MPI analysis used 16 nodes with 32 cores per node. The 68 distinct event, model, window and live-point combinations use 144 independent sampler chains. Each combination has its own downstream chain merge.

The original GW200105 pyEFPE analysis used precessing spins and a 20–340 Hz band. We retain both in its four local fits. The GW231224 pyEFPE comparison instead uses that event's aligned-spin priors, with H1 at 40–160 Hz and L1 at 20–160 Hz. At the released maximum-likelihood solution, those two windows end at quadrupole frequencies of 37.4 and 50.1 Hz. They retain at least 99.85% of their original predicted window power with the upper cutoff at 160 Hz. At the published upper cutoff of 1792 Hz, the modeled contribution from signal after the minimum-energy circular orbit amounts to 0.02–0.17% of the window power in the first and middle windows and 17–23% in the windows extending through merger. Both IMR models cover all terminal windows.

Each local eccentricity and angular prior uses the publication's numerical bounds at the window's reference frequency. These local priors differ from propagating a single prior from the original starting frequency. Physical waveform-generation failures exclude portions of this support, particularly for high sampled eccentricity at a late pivot. Assess the eccentricity posterior against the supported local prior before interpreting a decrease.

The relative covariance inversion residual stayed below $1.04\times10^{-7}$ across all six event and noise-model preparations. When the chains finish, compare the full and half budgets at each local frequency and check the independent chains before estimating the change between windows.
