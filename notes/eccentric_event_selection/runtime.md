# TD solver, waveform generation, and wall-clock cost

Completed on local TD commit cf7c65fc99e5a14e7536d70cbbe954fc02aed108 using an Apple M4, one thread per process, scipy 1.14.0, pyseobnr 0.3.6 and teobresums 0.0.2. Some independent timings ran concurrently. All scripts and timing JSONs in this folder are reproducible stages. No real-data parameter-estimation job was launched.

## Covariance

Set `likelihood_method="gohberg-semencul"`. The branch accepts `gs` as an alias. The Gaussian `TimeDomainGravitationalWaveTransient` defaults to `cholesky-solve-triangular`. In `bilby/gw/likelihood/time_domain.py`, `_GohbergSemenculToeplitzInverse` at line 177 builds its inverse generator by a Toeplitz solve; lines 272 and 504 compute the log determinant and cache; lines 548–568 evaluate the quadratic. Setup scales approximately as N² and each repeated quadratic scales as N log N with O(N) cached storage. A single dense float64 matrix at N=131,072 uses 128 GiB, before temporary copies and multiple detectors.

| Samples per detector | Equivalent at 2048 Hz | GS setup, s | GS quadratic, ms | Cholesky quadratic, ms |
|---:|---:|---:|---:|---:|
| 1,024 | 0.5 s | 0.0073 | 0.063 | 0.156 |
| 4,096 | 2 s | 0.065 | 0.176 | 4.52 |
| 8,192 | 4 s | 0.221 | 0.342 | — |
| 16,384 | 8 s | 0.793 | 0.862 | — |
| 32,768 | 16 s | 2.87 | 1.79 | — |
| 65,536 | 32 s | 10.43 | 4.67 | — |
| 131,072 | 64 s | 38.52 | 8.82 | — |

These are application-level quadratic-form timings with the native TD cache and a finite, positive aLIGO design PSD flattened below 10 Hz. Cholesky and GS agreed on the inner product to relative precision better than 5×10⁻¹⁵ at N≤4096. The conventional 32 s × 4096 Hz discovery setup for GW200105 has N=131,072. A 2048 Hz analysis would lower the Nyquist frequency to 1024 Hz and truncate the discovery analysis’s 1792 Hz upper band.

### Adjacent windows

The Gaussian `_use_time_band_cache` returns false at line 1123. Specifying `time_bands` alone leaves a single source parameter set across the full observed stretch. For local fits, build each residual on its retained samples and use its local covariance submatrix. For the joint calculation, assemble the full residual in time order for each interferometer, with contiguous half-open windows, and apply one full-stretch GS cache. An alternative is to reweight independent proposals with the full-to-separate likelihood ratio and report importance-sampling effective size. The injection example at line 217 uses a dense full covariance Cholesky for this correction; its dense step must be replaced for long stretches. Build noise/data conditioning on the continuous stretch before slicing, account for each site's arrival delay, and check for filtering-induced leakage and taper effects.

The adjacent-window check uses two half-second pieces in one colored Gaussian noise realization. The full GS and dense joint calculations give a log-likelihood change of −4.1946317006 under a local waveform perturbation. Multiplying the two single-window likelihoods gives −4.4400325259. This example illustrates what the cross-window terms contribute; their event-specific magnitude depends on the PSD, residual and boundaries. When generating waveforms with the GWSignal TD wrapper, check the epoch and peak timing explicitly; its `_extract_waveform` begins copying at the first array sample.

## Waveform timing

Direct TD aligned-spin, (2,2)-only IMR waveforms. Each entry is the median of three calls following a warm-up. Fixed representative masses and spins are for duration/cost planning. Numerical eccentricities and anomalies have model-specific meanings. Distance, sky, detector projection, sampling and MPI overheads are outside these numbers. Changing the local reference, flow or detector band changes the cost.

| Detector-frame masses | Start frequency and input e | SEOBNRv5EHM, s | TEOBResumS-Dalí, s | Generated duration, s (v5) |
|---|---|---:|---:|---:|
| 9+2 | 10 Hz, 0.23 | 2.545 | 4.392 | 144.48 |
| 9+2 | 15 Hz, 0.16 | 1.220 | 2.208 | 54.10 |
| 9+2 | 20 Hz, 0.12 | 0.691 | 1.327 | 26.07 |
| 9+2 | 40 Hz, 0.06 | 0.182 | 0.354 | 4.17 |
| 30+20 | 20 Hz, 0.15 | 0.0445 | 0.0509 | 1.24 |
| 100+80 | 10 Hz, 0.20 | 0.0271 | 0.0136 | 1.08 |

NSBH waveforms used 8192 Hz internally; BBH used 2048 Hz. At 2048 Hz, pyseobnr correctly rejected the 9+2 system because the (2,2) ringdown exceeded Nyquist. Generate sufficiently fast, low-pass and decimate before evaluating on a coarser detector grid when the retained band permits. Rerun this check for all selected higher modes. The v5 eccentric API requires its reference frequency to equal its start frequency. Sampling a local midpoint eccentricity while modelling earlier samples requires a validated backward/reference transformation (including the radial phase and epoch), or sampling an independent start eccentricity per window and transforming to a common local prior with the correct Jacobian. The TD branch supports GWSignal with eccentric parameters enabled. The dedicated Dalí wrapper in the separate SG checkout is absent on TD.

### Wall-time assumptions

For nominally two waveforms generated per joint call, start frequencies 20 and 40 Hz, and 10⁶ calls, the measured representative NSBH waveform costs are 243 core-hours for v5 and 467 core-hours for Dalí. At 32 workers and 50% effective parallel efficiency these correspond to 15.2 h and 29.2 h. A pure full-GS correction at N=131,072 for two detectors adds about 4.9 core-hours per million calls. These estimates require a validated local-start parameterization. Generating two entire low-frequency waveforms per call would roughly double the cost of one low-frequency waveform. Independent window runs can overlap in wall time subject to the actual core allocation. Inspect convergence, waveform rejection, per-call wall-time variation, and useful throughput in a pilot.

The public v6EHM FD PE file for GW200105 records 85,527,527 calls and 181,230 seconds at its top level (`sampling_time`). Its configuration requests 16 nodes × 32 tasks, two parallel analyses and 1,000 live points. These are requested resources; the result file alone does not establish realized utilization or elapsed time for both analyses. GW200129 and GW200208 record 104,754,791 and 58,644,155 calls respectively. These counts provide a scale for a full-dimensional analysis; the new joint TD posterior may require a different number. At 85.5 million calls, a 20+40-Hz two-piece v5 run using the quadrupole-only timing estimate above would take about 54 days on 16 effective workers; Dalí about 104 days. Hardware and sampler differ from the published run. The high-mode, event-specific timing below is preferable for full inference. The original PE was not rerun, and `parallel_bilby` and `sequince` were left held. [Public results](https://zenodo.org/records/22670485)

### Event-specific six-mode budget and PSD check

At the published GW200105 v6 maximum-likelihood masses and aligned spins (8.4931 and 2.1658 solar masses, −0.17395 and −0.02281), v5 generated its six positive-m modes at 8192 Hz in 0.646, 0.295 and 0.169 s for starts of 20, 30 and 40 Hz. These waveforms last 24.68, 8.57 and 3.96 seconds. Polyphase downsampling to 4096 Hz costs 3.6, 1.4 and 0.7 ms. The later starting frequencies use a leading-order estimate for the local eccentricity and fixed radial phase solely for timing. A start pair of 20+40 Hz therefore costs 0.815 s per joint waveform call or 226 core-hours per million calls and roughly 14.2 h at 16 effective workers. At 85.5 million joint calls this budget scales to 50.4 days. The corresponding 20+30 Hz budget is 261 core-hours or 16.3 wall hours per million. These figures measure waveform generation. Actual proposals, waveform alignment/interpolation, the detector likelihood and sampler determine end-to-end throughput.

I also tested the discovery L1 and V1 PSDs at 32 s, 1024 Hz sampling and 20–340 Hz using the actual TD branch's PSD interpolation, finite out-of-band patch, ACF, and GS cache. Because the branch generates a full-frame ACF with the same N-point inverse FFT as the full observed array, c[N−k]=c[k]. Its full Toeplitz matrix is circulant with eigenvalues fs PSD/2. This gives a stable independent FFT inverse for full frames. A restriction to a proper contiguous subwindow, or a full covariance constructed from a longer off-source ACF, is in general Toeplitz and noncirculant.

- L1 has no mask sentinels in this band. GS and the full-frame FFT agree to 2.8×10⁻¹⁴ relative for a fixed band-limited Gaussian test vector.
- The release uses a value of 1.0 strain²/Hz for excluded V1 bins. There are 161 such analysis-grid bins. The literal branch GS setup gives a nonfinite log determinant and quadratic; the full-frame FFT gives 1612.47942. At the wider discovery band there are also strong instrumental lines (e.g. L1 at 509.5 Hz).
- Explicit projection of the excluded modes, or inverse-noise weighting in the equivalent full-frame FFT, retains the intended mask. For a controlled numerical trial I replaced the V1 sentinels with 10⁴ and 10⁵ times the median physical PSD in-band. Both caches remained finite and GS matched the respective FFTs to relative 5.7×10⁻¹⁰ and 1.2×10⁻⁹. Compared with the original mask, absolute changes in the single test quadratic were 0.0030 and 0.00030. This test alone does not establish finite-cap robustness for real-data parameter estimation or for marginal subwindows. Verify subwindow solves, injection recovery, and posterior stability with the chosen line treatment.
- With contiguous windows and the full-frame circulant covariance, concatenate the window residuals and use the single FFT quadratic for the joint probability. For individual marginal windows, use their covariance submatrices. Fourier truncation of separately gated segments would impose different boundary conditions.

The event-specific timings and checks are in `timing_GW200105_ML.json` and `GW200105_covariance_20_340.json`.

## GW200105 pyEFPE pilot

At the original pyEFPE maximum-likelihood sample, a 20 Hz early template and an independently initialized 50 Hz late template took 50.05 ms together. Evaluating both full-frame detector quadratics took a further 3.37 ms. The median total was 53.62 ms over 41 warm evaluations. At 16 effective workers that is 0.93 hours per million paired calls and 9.3 hours per ten million. If the call count reached the published full-event v6 value of 85.5 million, the same pyEFPE throughput would imply about 3.3 days. Actual convergence, detector response, sky delays, calibration, I/O and sampler costs still need to be measured. The Virgo notch was capped only for this timing exercise. [Original model and timings](nsbh.md)

## Cost at the proposed cuts

Each timing uses the six v5EHM modes at the common-release ML masses, spins and orientation, with 8192 Hz native generation and one numerical thread on the same Apple M4. The early generator starts at the original waveform reference frequency, preserving the low-frequency part of higher harmonics. The late generator starts at the proposed cut with eccentricity read off the proxy track and a fixed radial anomaly for timing. These are sums of the per-waveform medians of seven warm repetitions. CPU budgets exclude detector quadratics, detector projection, conditioning, sampler overhead and waveform alignment.

| Event | Waveform starts (Hz) | Two waveforms (s) | Core-hours per million | Hours per million at 16 effective workers |
|---|---:|---:|---:|---:|
| GW200105 | 20, 51 | 0.759 | 210.9 | 13.2 |
| GW200129 | 10, 29 | 0.103 | 28.7 | 1.8 |
| GW230706 | 10, 54 | 0.221 | 61.3 | 3.8 |
| GW231224 | 10, 58 | 0.623 | 172.9 | 10.8 |

For GW230706 the v5 model automatically integrates backward to satisfy its minimum initial separation. The physical parameter reference and epoch must be aligned explicitly in a likelihood. For the GW200105 pilot pyEFPE is the much faster measured option. The comparison uses templates generated to their model endpoints. An early template that can terminate at the cut could reduce its cost. Reproduce with `benchmark_shortlist.py`; component measurements are in `timing_shortlist_pairs.json`.

## SEOBNRv6EHM availability

The model paper specifies public availability after LVK review. The latest public PyPI source release checked (0.3.7) and the official GitLab main (32e5d6373) list v5HM, v5PHM and v5EHM; neither exposes v6EHM. The only other public GitLab branch listed was `feat/input_mean_anomaly`. Native reproduction of v6 ML waveforms requires a released or author-provided implementation. The publication reports a 2–6× waveform speed improvement over contemporary eccentric EOB codes in its benchmarks; the table above uses measured v5 and Dalí values. [Model paper](https://arxiv.org/html/2605.28715v2) · [Official repository](https://git.ligo.org/waveforms/software/pyseobnr) · [PyPI](https://pypi.org/project/pyseobnr/)

## Reproduction

Set `PYTHONPATH` to the TD checkout at the stated commit and cap numerical-library threads at one. Use writable matplotlib and numba cache directories when needed. Run these from the output directory.

```sh
python runtime_benchmark.py covariance --sizes 1024 4096 8192 16384 32768 65536 131072 --out timing_covariance.json
python runtime_benchmark.py SEOBNRv5EHM --event NSBH --fs 8192 --out timing_SEOBNRv5EHM_8192.json
python runtime_benchmark.py Dali --event NSBH --fs 8192 --out timing_Dali_8192.json
python runtime_benchmark.py SEOBNRv5EHM --event lightBBH --out timing_SEOBNRv5EHM.json
python runtime_benchmark.py SEOBNRv5EHM --event heavyBBH --out timing_SEOBNRv5EHM.json
python runtime_benchmark.py Dali --event lightBBH --out timing_Dali.json
python runtime_benchmark.py Dali --event heavyBBH --out timing_Dali.json
python check_adjacent_covariance.py
python validate_event_covariance.py
python benchmark_candidate.py
```

The covariance and waveform tables are in `timing_*.json`; `published_call_counts.json` records the comparable fields directly from released HDF5s. The event-specific PSD files for GW200129 and GW200208 were extracted by `extract_gwtc3_psds.py` from checksum-verified GWTC-3 v3 posterior releases. [GWTC-3 release](https://zenodo.org/records/22685054)

The same extraction script also writes both detector PSDs for GW231224_024321, GW230706_104333 and GW231114_043211 from the checksum-verified GWTC-4.0 v3 release. [GWTC-4.0 release](https://zenodo.org/records/17602505)
