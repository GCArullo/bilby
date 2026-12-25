# GW170817 with the Livingston glitch

Start with [the hyperbolic likelihood](hyperbolic.ini) and
[excision before whitening](excise_before_whitening.ini). The first keeps
all the samples and fits the tails of the residual distribution. The
second removes all dependence on the marked strain samples. Comparing
the recovered chirp mass, mass ratio and tidal deformability tests how
much the treatment of Livingston matters.

For matched real-data and injection campaigns on CIT, see the
[GW170817 runbook](../../data_examples/Cluster_runs_and_utils/Special_events_configs/runbooks/gw170817_taylorf2_injection.md).

## Run locally

The tests used `bilby_greg` on TD (d917d497 plus the local windowed
likelihood changes) and `bilby_pipe_greg` (6a96344) alongside it.
Run from this directory in an environment with the Bilby Pipe
command-line tools, GWpy, LALSuite and Dynesty.

```sh
repo=$(git rev-parse --show-toplevel)
export PYTHONPATH="$PWD:$repo:$repo/../bilby_pipe_greg${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

# Only on a fresh checkout without the six prepared files in data/
if [ ! -f data/V1.hdf5 ]
then
    python3 prepare_data.py
fi

python3 verify.py
bilby_pipe hyperbolic.ini
```

The last command runs on the current machine with eight workers. Use a
compute allocation on a cluster. Each config has its own output directory.
The preparation script downloads about 1.3 GB and checks SHA-256 hashes.
The six derived inputs occupy 34 MB. Both sets of files are ignored by Git.

| Config | Treatment of the 2,048 marked L1 samples |
| --- | --- |
| [Hyperbolic](hyperbolic.ini) | Fit one shared pair of positive parameters α and δ to the whitened residuals. |
| [Gaussian](gaussian.ini) | Fit one shared standard deviation σ in whitened units. |
| [Excise before whitening](excise_before_whitening.ini) | Integrate out the original strain samples by Gaussian inpainting. |
| [Excise after whitening](excise_after_whitening.ini) | Drop the specified whitened samples. Whitening can spread the glitch past the window. |

H1 and V1 use the Gaussian likelihood throughout. L1 is Gaussian outside
the half-open interval `[125.139, 125.639)` s from the start of the segment.
This places a **chosen** ±0.25 s window around
[GPS 1187008881.389](https://gwosc.org/s/events/GW170817/GW170817.html).
The search gate used a different width and taper. To change the interval,
edit `time_window` in seconds in all four configs. Check the whitened
residuals on either side and repeat with a wider window.

## Published settings and analysis choices

- The [GW170817 source-properties analysis](https://arxiv.org/pdf/1805.11579#page=3)
  specifies the low-spin TaylorF2 phasing. The [public low-spin LALInference
  config](https://dcc.ligo.org/LIGO-T2100165/public) uses IMRPhenomD_NRTidal.
  It supplies a cross-check on shared settings, including 128 s, 4096 Hz
  sampling, a 23 Hz start, spin magnitudes up to 0.05, mass ratio down to
  0.125, independent tidal deformabilities in [0, 5000] and distance up to
  75 Mpc. We fix the [counterpart sky position](https://arxiv.org/pdf/1710.05452#page=3).
- [The source](gw170817_source.py) uses restricted TaylorF2, 3.5PN point
  particle and spin terms, tides through 6PN, a 100 Hz reference and the
  mass-dependent Schwarzschild ISCO. The analysis band extends to 2048 Hz.
  We use the installed LALSimulation implementation with its current
  spin-quadrupole prescription. The low-spin prior projects isotropic spins
  onto the orbital axis. Distance is uniform in volume from 1 to 75 Mpc.
- **Detector-frame chirp mass** is restricted to **[1.1970, 1.1980] solar
  masses**, with the uniform-component-mass Jacobian retained. The
  [published low-spin TaylorF2 interval](https://arxiv.org/pdf/1805.11579#page=18)
  is 1.1975 ± 0.0001 at 90% credibility. This is a targeted analysis.
  Repeat on [1.1968, 1.1988], the [GW170817 ROQ training range](https://arxiv.org/pdf/2210.15684#page=18),
  and check for lost tails before drawing conclusions. Keep identical signal
  priors across runs. The evidences are conditional on these choices.
- The configs hold calibration and PSD fixed. A calibration check needs the
  [response envelopes](https://dcc.ligo.org/LIGO-P1900040/public) and the
  full-grid likelihood. The calibration model in the official config has
  ten spline nodes per detector.
- Dynesty uses 1,024 live points, `acceptance-walk`, 30 accepted steps and
  `dlogz = 0.1`. We sample phase modulo π, an exact symmetry of restricted
  TaylorF2. Time, phase and distance enter the local residuals explicitly.
  The usual Gaussian marginalisations are disabled. With `use_ratio = False`,
  the sampler retains the noise-parameter normalisations. Check convergence
  with independent seeds and more live points before quoting results.

## Data and conditioning

[GWTC-1 v3](https://gwosc.org/eventapi/html/event/GW170817/) retains the
[L1 glitch](https://gwosc.org/GWTC-1/). The
[glitch-subtracted frames](https://dcc.ligo.org/LIGO-T1700406/public) are
useful as a separate control. [prepare_data.py](prepare_data.py) checks DATA
and CBC CAT1/2, downsamples the 16,384 Hz strain with LAL using 4 s of
padding on each side and takes GPS [1187008756, 1187008884). It tapers
the first and last 0.5 s once. There is no gate at the glitch.

Use the [event PSDs](https://dcc.ligo.org/LIGO-P1900011/public) on their
1/128 Hz grid, repeating the last value at Nyquist. Treat this as a fixed
noise model for the glitch-containing segment. The underlying TD class
uses a periodic covariance and large finite PSD below 23 Hz. Over seconds
1–110 the whitened standard deviations were 0.993, 0.994 and 0.989 in
H1, L1 and V1. This checks the scale only. Inspect autocorrelations and
sensitivity to the PSD before interpreting the fitted noise parameters.

## How the acceleration works

A standard [focused ROQ](https://arxiv.org/abs/2007.09108) compresses the
Gaussian inner products. Those two numbers cannot determine a nonlinear
sum over individual residuals. A TaylorF2 ROQ could also project the
interpolation basis onto the marked samples. The [267 linear and 10
quadratic elements](https://arxiv.org/pdf/2210.15684#page=18) were trained
for `mlgw_bns`. They would require fresh validation for TaylorF2 and the
local projection.

[The accelerated class](gw170817_fast.py) instead uses the smooth waveform
ratio behind [relative binning](https://arxiv.org/abs/1806.08792), applied
previously to [GW170817](https://arxiv.org/abs/1806.08793). See also
[time-domain heterodyning](https://arxiv.org/abs/2601.11239). This
implementation adds the following window correction.

1. At setup, whiten the data once. In each frequency bin, precompute the
   Gaussian cross term and the response of each interpolation polynomial
   in the L1 window. The grid has 97 bins with 24 Chebyshev nodes each.
2. At each proposal, evaluate the complex detector response divided by a
   fixed nonzero reference at the needed nodes. Sum the Gaussian terms.
   Restricted TaylorF2 has constant amplitude ratio below the cutoff, so a
   cumulative sum gives the template power. Integrate the last partial
   bin up to the proposed ISCO on the original grid.
3. Let B whiten the strain and W select the window. Reconstruct only
   `z = W B h`. The cross term omits the window, so add back
   `½ zᵀz` to the full negative half-norm. Add the chosen local log density
   at `W B d − z` for the two sampled models. Stop at the norm correction
   for excision after whitening.
4. For excision before whitening, use the inpainted data in the cross
   term. With `Q = BᵀB` and `LLᵀ = W Q Wᵀ`, the correction is
   `½ ‖L⁻¹ W Q h‖²`. The filled data satisfy `W Q d_filled = 0`.
   This implements the Gaussian marginal on the retained strain.

The bin widths use an empirical bound on the phase slope over the target prior.
The approximation is the interpolation of the complex ratio. The window
density itself is evaluated sample by sample. Compare the two sampled
noise models on the same data. The two excisions retain different
observables, so their absolute log evidences cannot be directly compared
to each other or to the full-data models.

## Conditional likelihood on raw strain

Split the raw Livingston residual `r = d − h` into the glitch interval G
and all outside samples O. The exterior has density N(0, C_OO). With
J = C⁻¹, the conditional Gaussian prediction for the glitch interval is
μ = −J_GG⁻¹ J_GO r_O. Both sides of the interval enter this prediction.
There is no pre-whitening.

The conditional model uses one quadratic form over all m samples in G,

    q = (r_G − μ)ᵀ J_GG (r_G − μ) = (Jr)_Gᵀ J_GG⁻¹ (Jr)_G.

The primary model (`conditional_hyperbolic`) uses a single multivariate
density proportional to exp(−α √(δ² + q)). It fits one pair α, δ. All
samples share the same radial weight, so one large outlier can downweight
the whole interval. The comparison (`conditional_gaussian`) uses
N(μ, σ² J_GG⁻¹). At σ = 1 it recovers the full stationary likelihood.
The determinant of C_OO equals det(C) det(J_GG), so the conditional
Jacobian cancels the extra exterior determinant in both models.

For the full-grid check we compute μ from the outside strain and evaluate
the conditional density directly. For speed we use the identity

    r_Oᵀ C_OO⁻¹ r_O = rᵀ J r − q.

The heterodyned TaylorF2 basis gives (Jh)_G on the original time grid.
For conditional windows longer than one second we interpolate the same
waveform ratios in frequency and take one inverse FFT. This avoids
reading a large projection matrix on every call. The FFT applies the
precision J. The data term (Jd)_G and its solve are cached. For the waveform
quadratic, the contiguous interval and periodic covariance make J_GG
Toeplitz. The Gohberg–Semencul formula evaluates its inverse quadratic
with two triangular FFT products. H1 and V1 use the fixed Gaussian PSD
over the entire segment. The window and PSD stay fixed at every proposal.

## Verification

[verify.py](verify.py) loads each config through Bilby Pipe, checks its
noise evidence and compares the fast and full likelihoods on 92 prior
draws and eight corner cases per config. It fails if any absolute
log-likelihood difference reaches 0.001. Median single-process timings
exclude setup and sampler overhead.

| L1 treatment | Full | Fast | Speedup | Max absolute Δ ln L |
| --- | ---: | ---: | ---: | ---: |
| Hyperbolic | 31.24 ms | 3.37 ms | 9.3× | 7.45 × 10⁻⁸ |
| Gaussian | 29.09 ms | 3.24 ms | 9.0× | 5.96 × 10⁻⁸ |
| Excise before whitening | 45.29 ms | 4.21 ms | 10.8× | 4.47 × 10⁻⁸ |
| Excise after whitening | 31.98 ms | 3.33 ms | 9.6× | 4.47 × 10⁻⁸ |

A two-worker, 40-live-point hyperbolic pilot also completed. Re-evaluating
all 197 returned samples on the full grid gave a maximum absolute
difference of 2.98 × 10⁻⁸. This checks sampler integration and interpolation
near the signal. Production convergence and robustness to prior boundaries,
window width and calibration remain to be checked.

For a direct run, copy a config, give it a fresh label and output directory,
and set `likelihood-type = bilby.gw.likelihood.WindowedTimeDomainGravitationalWaveTransient`.
Keep the same source and priors. Use the direct class when changing the
waveform, calibration or analysis grid. The local checks used Python 3.10,
LALSimulation 6.2.0, GWpy 3.0.13, SciPy 1.14.0 and Dynesty 3.1.0.
