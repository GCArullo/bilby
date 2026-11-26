# Low-mass candidates and GW200105

## Literature selection

GW200105_162426 is the low-mass target supported by multiple event-specific studies. The eccentric-precessing inspiral analysis reports a median eccentricity of 0.145 at 20 Hz and a 99% highest-posterior-density lower limit of 0.028 for a uniform prior. The frequency-domain likelihood uses 20–340 Hz, event PSDs, Livingston and Virgo, deglitched Livingston strain, and has median network SNR 13.7. Repeating the analysis from 25 Hz gave a similar posterior. The discovery release supplies the deglitched Livingston frame. The low-frequency scattered-light feature deserves a sensitivity test because the new early window relies heavily on the least sensitive part of the band. [Original analysis](https://arxiv.org/html/2503.15393v3) · [LVK discovery data](https://dcc.ligo.org/LIGO-P2100143/public)

Eccentric IMRPhenomTEHM and EOB reanalyses also find eccentric solutions. Joint precession–eccentricity SEOBNRv6EPHM inference gives a base-ten log Bayes factor of about 0.7 for eccentricity. A study that marginalizes over astrophysically motivated eccentricity priors reports a natural-log Bayes factor of at most 0.9 for aligned eccentric signals versus precessing circular signals. Waveform and prior sensitivity, including alternate eccentricity modes, warrant carrying multiple high-likelihood solutions through any injection study. [IMRPhenomTEHM](https://arxiv.org/abs/2506.01760) · [Precessing EOB](https://arxiv.org/abs/2508.12460) · [SEOBNRv6EPHM](https://arxiv.org/html/2609.01568v1) · [Astrophysical-prior analysis](https://arxiv.org/abs/2605.18742)

A published evolution test recovered eccentricity at lower cutoffs of 18, 20, 23, 25, 30, 35 and 40 Hz, comparing each with transport of the 18 Hz posterior. Its likelihoods retain increasingly short, overlapping portions of the spectrum. All seven event analyses passed its eccentricity-exclusion criterion, and the measured/predicted differences included zero at 68%. The matched zero-noise injection failed the eccentricity-exclusion criterion at 35 and 40 Hz. This gives a positive control and also illustrates the challenge of establishing a decrease with disjoint stretches and independent nuisance parameters. [Frequency-evolution test](https://arxiv.org/html/2509.26152v2)

GW170817, GW190425, GW190426, GW190917, GW200115 and GW230529 are all compatible with circularity in the pyEFPE study. Independent BNS analyses gave upper limits for GW170817 and GW190425. GW230518_125908 and GW230529_181500 were consistent with zero in the O4a/b eccentric NSBH search. A multi-waveform analysis finds GW190814 consistent with circularity. A model including line-of-sight acceleration returned a nonzero representative eccentricity but a Bayes factor of 0.64 over its baseline, and the authors found no significant support. [Multi-waveform study](https://arxiv.org/abs/2508.00179) · [Acceleration study](https://arxiv.org/abs/2605.21955). A projected sensitivity for a simulated GW190814-like binary is distinct from an event-level eccentricity claim. The low-mass scan identified GW200105 as the only positive case among these systems. [Seven-event study](https://arxiv.org/abs/2603.22461) · [BNS limits](https://arxiv.org/abs/2005.14146) · [O4a/b NSBH search](https://arxiv.org/abs/2610.37997) · [GW190814-like simulation](https://arxiv.org/abs/2512.16289)

## Eccentric maximum-likelihood rows

Highest finite log likelihood among released posterior rows, using zero-based indexing. Detector-frame masses are in solar masses. The pyEFPE reduced release supplies detector-frame chirp mass and mass ratio, plus source masses and redshift. Multiplication by one plus redshift recovers the two detector-frame masses. Likelihood values have release-specific normalizations and frequency bounds.

| Waveform | Likelihood band, Hz | ML row / rows | Detector masses | Eccentricity at 20 Hz | Released log likelihood |
| --- | --- | --- | --- | --- | --- |
| pyEFPE, fiducial | 20–340 | 24747 / 38022 | 12.14806, 1.61292 | 0.147137 | 89.99344 |
| pyEFPE, robustness | 20–280 | 10052 / 28877 | 12.11776, 1.62550 | 0.144244 | 87.77016 |
| SEOBNRv6EPHM | 20–1792 | 7652 / 14003 | 8.24474, 2.21486 | 0.136312 | 104.09359 |
| IMRPhenomTEHM, uniform-e default | 20–3584 | 16012 / 16013 | 8.50401, 2.16052 | 0.137296 | 99.12392 |

The fiducial pyEFPE analysis has a 32 s strain frame. Its reduced posterior omits per-detector SNRs. The corresponding optimum-template SNRs in the v6 release are 14.38 (L1) and 2.91 (V1). The IMRPhenomTEHM template starts at 17 Hz, with its likelihood starting at 20 Hz in both detectors. The released records and checksums appear in `nsbh_rows.json`. [pyEFPE posterior](https://doi.org/10.5281/zenodo.18485978) · [SEOBNRv6EPHM posterior](https://doi.org/10.5281/zenodo.22065790) · [IMRPhenomTEHM posterior](https://doi.org/10.5281/zenodo.15576673)

## Native frequency track

In pyEFPE, eccentricity is the post-Newtonian time eccentricity in ADM coordinates. The secular quadrupole frequency is twice the orbit-averaged azimuthal frequency, as given by Eq. 116 of the model paper. We integrated the authors’ 3PN secular evolution, using the released fiducial ML row. The reduced product preserves both spin magnitudes, effective aligned spin and effective precession spin. For this particular row those four quantities uniquely determine both spin tilts. The smaller companion's largest possible weighted in-plane spin falls below the released effective precession spin, so the primary's perpendicular spin is fixed; the positive primary aligned-spin branch would require the secondary aligned spin to exceed its magnitude. The remaining relative spin azimuth is absent. Across 32 uniformly spaced choices its variation changes the duration by 0.701 ms and eccentricity at 40 Hz by 0.00000023. This is a check across the sampled azimuths. The released analysis code version is unspecified. These calculations used authors' code revision 5399e06cebdc8cc776b9b5ac11cd1470d12d33b6. [Model Table I and Eqs. 116–118](https://arxiv.org/html/2502.03929v2) · [Authors’ code](https://github.com/gmorras/pyEFPE/tree/5399e06cebdc8cc776b9b5ac11cd1470d12d33b6)

| Secular frequency, Hz | Time after 20 Hz, s | Time eccentricity |
| --- | --- | --- |
| 20 | 0.000 | 0.14714 |
| 25 | 10.645 | 0.11660 |
| 30 | 15.891 | 0.09581 |
| 35 | 18.773 | 0.08084 |
| 40 | 20.488 | 0.06959 |
| 60 | 23.146 | 0.04349 |
| 100 | 24.136 | 0.02320 |
| 200 | 24.394 | 0.00907 |

The native quadrupole frequency reaches 319.529 Hz at the implementation's Schwarzschild-ISCO stopping condition, 24.421 s after 20 Hz. Harmonics operate across a wider detector-frequency range. For observations keep the full analysis frame and align disjoint cuts using a reproducible geocentric time convention. Pad the waveform early enough for harmonics to contribute when the secular quadrupole frequency is below the detector low-frequency cutoff.

## Reproduction

Run `python nsbh_extract.py` to cache the three releases and recompute all four rows, or set TMPDIR to a previous download cache. Clone and build the pinned pyEFPE revision, put the checkout on PYTHONPATH, and run `python nsbh_pyefpe_track.py` to produce `nsbh_pyefpe_track.txt`. The output columns include the azimuth-zero track and the ranges across the 32 angles.

`psds/GW200105_discovery_psds.npz` contains L1 and V1 arrays. Each has frequency in Hz and the one-sided strain PSD in SI units, tabulated every 1/32 Hz. They come from `C01:PhenomXPHM_high_spin/psds/{L1,V1}` of the linked LVK discovery product. The source values below the tabulated science band include placeholders; use the supported analysis band. [LVK HDF5 file](https://dcc.ligo.org/public/0175/P2100143/002/GW200105_162426_posterior_samples_v2.h5)

The published SEOBNRv6EPHM benchmark used 1,000 live points, 70 million likelihood evaluations and 41 hours on 16 nodes of 32 cores for the full GW200105 analysis. The published time is a useful external benchmark for this waveform and sampling configuration. A local time-window analysis still requires timing its own complete likelihood. [Table I and End Matter](https://arxiv.org/html/2609.01568v1)

For an independent local waveform timing, seven warm trials of the authors’ native pyEFPE constructor and `generate_tdomain_waveform(delta_t=...)` gave median times of 33.4 ms at 1024 Hz and 41.4 ms at 2048 Hz, using 25,007 and 50,014 samples respectively. Initialisation took 27–28 ms and accounts for most of the 1024-Hz cost. This uses the fiducial ML masses, eccentricity and spin tilts, relative spin azimuth π/2, inclination 1.3 rad, single-thread BLAS and one full inspiral waveform per call. Both polarizations were finite. The upstream amplitude interpolation emitted NumPy matmul warnings on this host. The strictly intrinsic secular calculation can disable amplitude interpolation entirely.

The paired 1024 Hz benchmark uses one 20 Hz and one 50 Hz pyEFPE independent waveform per call, samples both polarizations only in their respective windows, then evaluates a complete 32 s Gohberg–Semencul noise norm per detector. On 41 warmed trials the two waveforms took 50.05 ms, including their constructors and polarization evaluation, and both cached solves took 3.37 ms. The total with a fixed antenna contraction was 53.62 ms, or 14.9 single-core hours per million paired calls on the test host. Sky delays, calibration, conditioning, sampler overhead and communications are additional. Regenerate with `benchmark_pyefpe_pair.py` and inspect `timing_pyefpe_pair.json`.

The discovery V1 PSD uses 161 bins of value 1 over the inclusive 46–51 Hz interval as a notch flag. Directly using those placeholders as physical PSD values made the branch's finite-precision covariance recursion diverge. For timing only, the benchmark capped those bins to 100 times the largest regular PSD in 20–340 Hz and constructed finite positive event covariances. A data-analysis implementation must validate its notch treatment and cross-window covariance. The L1 curve has no such placeholders in this band.
