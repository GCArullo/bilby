# GW170817 TaylorF2 injection on CIT

All 17 runs use the same three strain files. Follow the [event setup](../../../../production_configs/gw170817_taylorf2/README.md)
for the TaylorF2 phase convention, the fixed sky position and the heterodyned
likelihood. The analysis covers 128 s from GPS 1187008756 at 4096 Hz.
The template starts at 23 Hz and ends at the proposed ISCO.

## Conditional recovery on raw strain

Use the [conditional likelihood](../../../../production_configs/gw170817_taylorf2/README.md#conditional-likelihood-on-raw-strain)
on the original GWOSC segment and on the existing injection. In each
dataset, `conditional_hyperbolic` fits one multivariate L1 block with
independent log-uniform priors α ∈ [0.001, 100] and δ ∈ [0.001, 1000].
`conditional_gaussian` fits a log-uniform σ ∈ [1, 1000] for that block.
The exterior uses a fixed Gaussian PSD. Both runs keep all samples.

Use the same raw L1 interval **[495411, 514867)** on the 4096 Hz grid
starting at GPS 1187008756 for both datasets. It spans 4.75 s, from
1187008876.949951 to 1187008881.699951 GPS. The target is an exterior
glitch norm ρ_O below one. Compute it from the released T1700406-v3
glitch alone (`L1_glitch.npy`) and the campaign L1 PSD, before fitting
the BNS. The exterior O includes both sides of the interval G.

With J = C⁻¹, set x equal to the glitch on O and zero on G. Form
b = (Jx)_G and solve J_GG y = b. The marginal exterior norm satisfies
ρ_O² = xᵀJx − bᵀy. Equivalently, fill the gap with −y and evaluate
the full quadratic on that completed series.

| Raw L1 interval | Exterior glitch norm |
| --- | ---: |
| No block | 708.930 |
| [512437, 514616), 99.90034% of squared strain | 6.265 |
| ±1 s around GPS 1187008881.389 | 6.201 |
| [495411, 514867), including the early features | 0.09934 |

Two features about 4.43 and 3.53 s before the main glitch account for
most of the remaining power in the ±1 s case. The wider block leaves a
margin below one for the released reconstruction. The injected BNS has
L1 norm 26.20 overall and 21.42 in the exterior alone. A shared radial
weight can downweight all 4.75 s of the interior.

For small δ the α-dependent log density approaches m log α − α√q.
Its maximum is at m/√q, about 27 for m = 19456 and q ≈ 520500 at the
pilot waveform. The previous upper bound of 10 would truncate the fit.

Stage in a fresh directory, using the TD environment with the conditional
implementation installed. The checks run in scratch space so that the
production worker creates its own data dump.

```bash
set -e
CFG=$(git rev-parse --show-toplevel)/examples/gw_examples/production_configs/gw170817_taylorf2
ROOT=$HOME/public_html/GWTC_parametric_noise/Runs/GW170817
OUT=$ROOT/TaylorF2_conditional_wide_$(date -u +%Y%m%d_%H%M%S)
export PATH="$HOME/envs/bilby_TD_170817_conditional_wide/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$OUT/real" "$OUT/injection"
for kind in real injection; do
    ln -s "$ROOT/TaylorF2_${kind}_20261217/data" "$OUT/$kind/data"
    flags=(--conditional)
    if [ "$kind" = real ]; then flags+=(--real-data); fi
    python "$CFG/submit_injection.py" "$OUT/$kind" "${flags[@]}"
    for mode in conditional_hyperbolic conditional_gaussian; do
        check=$(mktemp -d "$HOME/AI_tmp_files/gw170817_check.XXXXXXXX")
        ln -s "$OUT/$kind/data" "$check/data"
        cp "$OUT/$kind/$mode/config.ini" "$check/"
        (cd "$check" && python "$OUT/$kind/source/run_injection.py" --check)
    done
done
for kind in real injection; do
    (cd "$OUT/$kind/submit" && condor_submit_dag -batch-name "GW170817_conditional_wide_$kind" "$kind.dag")
done
```

## What was injected

* [injection.json](../../../../production_configs/gw170817_taylorf2/injection.json)
  contains the BNS parameters of the highest joint likelihood sample saved
  in our 40-live-point, real-data hyperbolic pilot with a ±0.25 s L1 window.
  This estimates the maximum within that run. The noise parameters are discarded.
  The sample is row 1336 of 1337 nested samples, counting from zero, in
  `GW170817_TaylorF2_hyperbolic_result.hdf5` (SHA256
  `c997163d70c6468be0ad234c38497b8fad708687c56129fe2dc217923e248fad`).
* Generate the BNS on the full Fourier grid and project it into H1, L1 and V1.
  Independent Gaussian draws from seed 170817 are coloured using the inverse
  of the analysis whitener with the [GWTC-1 PSDs](https://dcc.ligo.org/LIGO-P1900011/public).
  Below 23 Hz the PSD is ten times the largest in-band value in each detector.
  This keeps the time-domain covariance invertible.
* Only L1 receives the full median [BayesWave glitch](https://dcc.ligo.org/LIGO-T1700406/public)
  at its original time and amplitude. Check that subtracting the released
  glitch channel reproduces the cleaned strain before resampling. Keep the
  tails outside each window. The BNS optimal SNRs are 19.15, 26.20 and 2.96
  in H1, L1 and V1. The L1 glitch alone has whitened norm 708.93.

## Recovery

The control uses unit variance throughout. Its auxiliary L1 partition cancels
in the Gaussian likelihood. For each other row run all four L1 half-widths
(250, 500, 750, 1000 ms), centred at GPS 1187008881.389. H1 and V1 always
use the stationary Gaussian likelihood.

| Run prefix | Treatment inside the L1 window |
| --- | --- |
| `gaussian` | Fit one common standard deviation to the whitened residuals. |
| `hyperbolic` | Fit one shared pair of hyperbolic parameters α and δ. |
| `excise_before_whitening` | Marginalise the original strain samples by Gaussian inpainting of the residual. |
| `excise_after_whitening` | Omit the whitened residual samples. Glitch power can leak across the edges. |

Dynesty uses 1024 live points, eight CPUs, acceptance walks with 30 accepted
steps and a stopping threshold of 0.1 in log evidence. Each worker verifies
the input checksums. Bilby Pipe reads the pre-injected strain with
`injection = False` to avoid adding the signal twice. The result records
the injected BNS parameters.

## Reproduce

Use the TD Bilby branch and bilby_pipe_greg at 6a96344. Stage in a fresh
directory on shared storage. The original campaign used
`TaylorF2_injection_20261217` and copied the generated data bundle to CIT.
The first block can also run locally. Save the large downloads in scratch.

```bash
CFG=$(git rev-parse --show-toplevel)/examples/gw_examples/production_configs/gw170817_taylorf2
OUT=$HOME/public_html/GWTC_parametric_noise/Runs/GW170817/TaylorF2_injection_$(date +%Y%m%d_%H%M%S)
scratch=$(mktemp -d "$HOME/AI_tmp_files/gw170817.XXXXXXXX")
frame=L-L1_CLEANED_HOFT_C02_T1700406_v3-1187008667-4096.gwf
curl -fL "https://dcc.ligo.org/public/0144/T1700406/003/$frame" -o "$scratch/$frame"
curl -fL https://dcc.ligo.org/public/0158/P1900011/001/GWTC1_GW170817_PSDs.dat -o "$scratch/psd.dat"
python "$CFG/prepare_injection.py" "$OUT/data" "$scratch/$frame" "$scratch/psd.dat"
```

On CIT, use the environment that the workers will run in. Staging records
the absolute Python executable and copies the analysis code into the campaign.
The check compares the fast and full-grid log likelihood at the injection.
The stationary check also reconstructs the Gaussian draws.

```bash
export PATH="$HOME/envs/bilby_TD_170817/bin:$PATH"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python "$CFG/submit_injection.py" "$OUT"
check=$(mktemp -d "$HOME/AI_tmp_files/gw170817_check.XXXXXXXX")
ln -s "$OUT/data" "$check/data"
cp "$OUT/stationary/config.ini" "$check/"
(cd "$check" && python "$OUT/source/run_injection.py" --check)
cd "$OUT/submit"
condor_submit_dag -batch-name GW170817_TaylorF2_TD injection.dag
```

Logs are under `submit/logs`. Results go to
`<tag>/outdir/result/GW170817_injection_<tag>_result.hdf5`.
Compare posterior offsets and widths against the injection, especially for
chirp mass, mass ratio and tidal deformability. Excision changes the observed
data, so a raw evidence difference across masks has no direct Bayes-factor
interpretation. One noise draw alone cannot establish ensemble bias.

## Repeat on real GW170817

Use the same 17 configurations and priors. Read the original H1, L1 and V1
[GWOSC v3 strain](https://gwosc.org/eventapi/html/GWTC-1-confident/GW170817/v3/)
with the Livingston glitch present. The original campaign used
`TaylorF2_real_20261217`. Use a fresh directory. Prepare the files once,
then stage on CIT. If preparing locally, copy only the three detector HDF5s,
the three PSD text files and the manifest into the campaign data directory.

```bash
CFG=$(git rev-parse --show-toplevel)/examples/gw_examples/production_configs/gw170817_taylorf2
OUT=$HOME/public_html/GWTC_parametric_noise/Runs/GW170817/TaylorF2_real_$(date +%Y%m%d_%H%M%S)
export PATH="$HOME/envs/bilby_TD_170817_real/bin:$PATH"
mkdir -p "$OUT"
(cd "$OUT" && python "$CFG/prepare_data.py")
python "$CFG/submit_injection.py" "$OUT" --real-data
cd "$OUT/submit"
condor_submit_dag -batch-name GW170817_TaylorF2_real real.dag
```

The manifest sets `injection` to null. The worker verifies every checksum
and the real-data label. In `--check` mode the pilot point is used only to
compare likelihoods. The production sampler receives no injection parameters.
Results go to `<tag>/outdir/result/GW170817_real_<tag>_result.hdf5`.
Compare these posteriors with one another. Only the simulated campaign
has a known injected signal.

## Fit a glitch waveform in Livingston

Run each of `sg1` and `sg2` on the same GWOSC and simulated strain as above.
The coherent TaylorF2 source is unchanged. Only L1 gets the sum of one or
two detector-frame sine-Gaussians. Use unit Gaussian noise throughout, as in
the stationary control. The auxiliary time partition cancels. The centre-time
prior does not truncate the waveform.

Each burst has five independent parameters. In this configuration,
`sine_gaussian_<index>_L1_time_offset` is measured from **GPS 1187008881.389**
in L1. The source corrects for Bilby's CBC arrival shift, so moving the BNS
does not move the glitch. The burst uses Bilby's detector-local plus and
cross sum, with the following exploratory priors.

| Parameter | Prior |
| --- | --- |
| Time offset | Uniform from −1 to +1 s |
| Frequency | Log-uniform from 10 to 512 Hz |
| Q | Log-uniform from 0.1 to 12 |
| hrss per polarisation | Log-uniform from 1e−23 to 1e−19 strain √s |
| Phase offset | Uniform on [0, 2π), periodic |

The released glitch has substantial power near the 23 Hz analysis edge.
A broad pulse can have a lower centre frequency while contributing within
the band. Check the lower frequency and Q boundaries in the posterior.
The two bursts are exchangeable. Sort complete parameter tuples before
interpreting component-specific summaries. No SG values are injected.
The simulated glitch is still the full BayesWave reconstruction.

The fast likelihood adds (d−h|g) − (g|g)/2 in L1 for the sum g of the
bursts. It removes the fixed glitch time, then uses 48 Chebyshev nodes
per 2 Hz cell for the remaining spectrum and power. Weights include the
full-resolution PSD and CBC basis. Only the CBC terminates at ISCO.
Use `--check` to compare against the direct waveform before sampling.
Dynesty uses 2048 live points and the same remaining sampler settings.
Compare log evidences with the matching stationary control on the same data.

Run on CIT from the TD checkout in the SG environment. Use new directories
so that existing checkpoints and submitted source copies stay intact.

```bash
CFG=$(git rev-parse --show-toplevel)/examples/gw_examples/production_configs/gw170817_taylorf2
ROOT=$HOME/public_html/GWTC_parametric_noise/Runs/GW170817
OUT=$ROOT/TaylorF2_sg_$(date +%Y%m%d_%H%M%S)
export PATH="$HOME/envs/bilby_TD_170817_sg/bin:$PATH"
mkdir -p "$OUT/real" "$OUT/injection"
for kind in real injection; do
    ln -s "$ROOT/TaylorF2_${kind}_20261217/data" "$OUT/$kind/data"
    flags=(--sine-gaussians)
    if [ "$kind" = real ]; then flags+=(--real-data); fi
    python "$CFG/submit_injection.py" "$OUT/$kind" "${flags[@]}"
    (cd "$OUT/$kind/submit" && condor_submit_dag -batch-name "GW170817_sg_$kind" "$kind.dag")
done
```

When opening HDF5 results in Bilby, add the corresponding campaign
`source` directory to `PYTHONPATH` to resolve the saved waveform function.
