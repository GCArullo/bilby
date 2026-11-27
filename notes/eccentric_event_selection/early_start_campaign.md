# Eccentricity campaign with early waveform initialization

The replacement campaign covers the original four events and adds GW190521 and GW231123, each divided into two adjacent windows of approximately equal network SNR. All splits cover their selected frames. Each window has an independent Bilby fit.

## Waveforms and inference

Initialize each waveform from an early physical orbit and generate through its endpoint before selecting detector samples in the likelihood. Validate the initialization, orbital reference, recovered local quantities, model domain and numerical turn-on for each model. A model rejection must remain visible in the sampler diagnostics.

## Software and execution

Build and register the TD container, verify the software actually used by the workers, prepare and validate the event noise covariances, and submit into a fresh campaign directory. Preserve the original inputs, queue snapshot and results. Use the published full and half live-point configurations with unchanged maximum MCMC length and chain count.

## Results and routine reporting

For each eccentric run report the waveform-initialization failures, denominator, fraction and eccentricity–anomaly plot. When a run is incomplete, identify the covered interval or workers. If the check is unavailable, say so. Inspect the measured support and the prior at the frequency quoted alongside each posterior.

We used the individual window covariances when balancing the SNR. For GW190521, the requested common cut minimizes the largest departure from equal fractions of independent-window signal power across the high-eccentricity Dalí maximum and the highest-likelihood released row the v5 model can generate. For GW231123 a common cut balances the Dalí signal and also closely balances the v5 signal. Timing offsets in this table are relative to the released geocentric epoch.

| Event | Full bounds (s) | Cut | Independent network SNR, early / late | Fraction of the whole-frame whitened signal power before the cut |
|---|---:|---:|---:|---:|
| GW190521, Dalí | −6 to +2 | +17.94 ms | 6.49 / 9.92 | 32.9% |
| GW190521, SEOBNRv5EHM | −6 to +2 | +17.94 ms | 9.30 / 6.10 | 66.7% |
| GW231123 | −6 to +2 | +22.46 ms | 10.89 / 10.81 | 60.4% |

For GW190521, the early window contains 30.0% or 69.9% of the sum of marginal squared SNRs for the two model-supported branches. Their separate equal-SNR cuts would be +27.34 ms and +12.16 ms. Both production fits deliberately keep the same samples.

For GW231123, bisecting the additive whole-frame power instead gives independent SNRs of 6.73 and 11.66. The single PSD-weighted full-frame norm includes correlations across the cut. In each window the likelihood uses the covariance of its own samples. The original detector bands are 11–448 Hz for all three detectors in GW190521 and 20–448 Hz in Hanford and Livingston for GW231123.

For a campaign status check, run `report_window_failures.py BASE` with the campaign Bilby installation. For completed chains, inspect the JSON summary and PNG named for the chain. Open the corresponding merged plot when all its source chains are complete. The denominator is the number of instrumented sampler likelihood evaluations, including repeated evaluations after a restart. It excludes prior-only rejections and posterior conversion.

The 144 superseded chains had zero starts at removal. On the CIT collector, 8 cores and 16 GiB fit 339 partitionable slots in a point-in-time availability check. The old 64-core, 64-GiB request fit three. A dedicated 8-core job matched in 39 seconds. On that single host, two sweeps of 48 GW230706 v5 likelihood evaluations took 85.3–97.2 s with one worker, 25.2–27.1 s with four, and 14.2–14.4 s with eight. All six sums agreed. This benchmark used the archived likelihood to isolate multiprocessing performance and excluded initialization and pool startup. It measures the rate for this workload, not the time required for an entire nested-sampling chain.

The sampled eccentricity and anomaly now describe the early orbital state in each independent fit. Read `eccentricity_local` and `eccentricity_local_reference_hz` for the local comparison. SEOBNRv5EHM and pyEFPE use the native dynamical eccentricity. Dalí uses a coordinate eccentricity from the apastron and periastron envelopes, available only when both bracket the local frequency. Missing crossings are explicitly flagged. The local prior induced from the early-state prior can be sampled with `sample_window.py BASE EVENT MODEL WINDOW full 0 --local-prior 1000`.

On a stratified 16-proposal GW230706 prior check, both EOB models generated all 16 waveforms at 10 Hz. Across the three old local references, SEOBNRv5EHM generated 9, 2 and 0, while Dalí generated 15, 9 and 7. For GW190521 the two models generated 7 and 11 of 16, and for GW231123 they generated 5 and 6 of 16. The matched quantiles label different intrinsic states at different references. These are waveform support screens; the production failure fractions come from each run's sampling counters.
