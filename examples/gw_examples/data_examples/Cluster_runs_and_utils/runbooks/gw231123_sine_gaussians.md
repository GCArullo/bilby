# GW231123 Sine-Gaussian Runs

Injected SG values for the injection commands are read from `runbooks/injected_sine_gaussian_values.json`.

The three supported SG modes are:

- `coherent`: all SGs share the CBC sky position and polarization angle.
- `coherent-independent`: all SGs are coherent across detectors and share a
  separately sampled `ra`, `dec`, and `psi`.
- `incoherent`: SG parameters are detector-local and are not constrained by a
  network antenna response.

In `coherent-independent` mode, each SG retains its own `hrss`, `Q`,
`frequency`, `time_offset`, and `phase_offset`. The time offset remains relative
to the CBC geocentric time; the detector delays use the independently sampled
SG sky position.

```
BASE_DIR="$(git rev-parse --show-toplevel)"
REAL="$BASE_DIR/examples/gw_examples/data_examples/Cluster_runs_and_utils/submit_runs_real_data.py"
INJ="$BASE_DIR/examples/gw_examples/data_examples/Cluster_runs_and_utils/submit_runs_injection.py"
MONITOR="$BASE_DIR/examples/gw_examples/data_examples/Cluster_runs_and_utils/monitor_runs.py"
SG_JSON="$BASE_DIR/examples/gw_examples/data_examples/Cluster_runs_and_utils/runbooks/injected_sine_gaussian_values.json"
L1_PRIOR="$BASE_DIR/examples/gw_examples/data_examples/Cluster_runs_and_utils/Prior_templates/GW231123_L1_template.prior"
INJECTION_POSTERIOR="/home/gregorio.carullo/src/bilby_greg/examples/gw_examples/data_examples/Cluster_runs_and_utils/LVK_posteriors/GW231123/posterior_samples.h5"
BASE="$HOME/public_html/GW231123/t_Student/Runs_injections_gw231123_sine_gaussians"
MAXMCMC=5000
```

Condor jobs use the Bilby container by default. Before the first submission,
run `make publish` on CIT, or `make publish CIT=false` elsewhere, in
`Cluster_runs_and_utils/container_creation`; the launcher selects the current
Git branch from `container_images.json`. The OSDF URL remains readable from
worldwide IGWN execution sites even though its namespace contains `/cit/`.
On CIT, run `htgettoken -a vault.ligo.org -i igwn` before submitting and
complete browser approval if prompted. The saved refresh token lets HTCondor
renew the credential used to fetch the container from OSDF.
Publish and register a new official image before production submissions. Use
`--no-container` only for local testing.

Generated configs enable file transfer and the worldwide IGWN pool with
`transfer-files=True`, `osg=True`, and `desired-sites=None`. Do not pass
`--require-epnfs` for worldwide execution; that option deliberately restricts
jobs to CIT nodes exposing EPNFS.

Immediately before calling `bilby_pipe`, the launchers verify that every local
frame/data file, PSD, calibration envelope, and additional transfer path in the
rendered config exists. Remote URLs are not treated as local paths.

Both launchers submit by default. Add `--dry-run` if you only want to write
the ini/prior files. The templates use `maxmcmc=5000`; the commands below
set this explicitly with `--maxmcmc "$MAXMCMC"`. Run and web outputs are written
below `$HOME/public_html/GW231123` by default, with each summary in
`Runs/<run-name>/web`.

Before submitting a copied or renamed workflow, compare the PESummary
`--webdir` in the DAG with `transfer_output_files` in the page submit file.
Both paths must point to the same worker directory. Include the full run
suffix, such as `_A_parallel_bilby24`, in both. Otherwise PESummary can
finish successfully and HTCondor will hold the job during output transfer.

For a CBC-only injection recovered with the transdimensional 0, 1 or 2 SG
model, set `n_sg=0` in the injection metadata before computing per-detector
likelihoods. Keep the sampled `n_sg` values free. Test the injection and one
sample from each populated model through posterior conversion. If conversion
fails after sampling, preserve the intermediate HDF5 file and retry conversion
from its saved samples. Check that the samples and evidence are unchanged.

#### Resuming a CPNest chain after worker scratch failures

If CIT holds a chain at the shadow-start limit, check its event log and
`NumVacatesByReasonPreExecution`. Repeated `Failed to create LV for scratch dir`
events occur before CPNest starts. The strong-amplitude chain had an 18 GB
checkpoint and used about 405 GiB of RAM on its last execution.

Copy the chain's complete checkpoint directory from the job spool before
replacing the held node. Verify the copy against the source, then load
`nested_sampler_resume.pkl` and every `sampler_<i>.pkl` in the original
CPNest environment. Record the saved iteration and live-point count.

For a checkpoint this large, use a CIT shared-filesystem job. Bind a writable
copy of the checkpoint at CPNest's original output path inside the pinned
image. Keep the existing analysis arguments, seed and result path. Size the
memory request from the job's measured usage and request local disk for the
remaining scratch files. Set `APPTAINERENV_TMPDIR=/tmp` in the launcher.
Python creates the CPNest manager's Unix socket there. A long recovery path
can exceed the socket address limit before CPNest opens its checkpoint. On
the pinned image, start the eight-worker `RunManager`, connect one producer
and shut the manager down to check the socket path.

If the DAG has a node retry available, test the
revised submit file with the node's actual arguments, then retry that node.
Check the new job ID under the original DAG and confirm CPNest reloads the
saved state when it starts.

#### Recovering a Dynesty chain at the shadow-start limit

The submit directory can contain a valid but older `*_resume.pickle`.
Compare it with the copy in the held job's spool. Back up the newest state
and open it in the run's pinned Bilby environment. Record the iteration,
likelihood-call count and live-point count. Keep the existing public copy
before placing the validated file at the path the analysis reads.

If the event log shows repeated scratch or image-transfer failures, run the
retry on CIT shared storage with the original image, data and arguments.
Use the analysis node's DAG retry and check its first sampler log for the
checkpoint read. A job that has already started can continue from its own
spool.

#### Recovering a PESummary page from a completed run

Before using a merge, check every chain named in the DAG's merge arguments.
An MPI worker can abort after creating an empty HDF5 file. Older versions
of `bilby_result --merge` warn about unreadable inputs and can still write
a result from the surviving chains. Check the explicit input paths in the
run's Bilby environment. For example, for three chains, set `result_dir`
and `analysis_label` to match the DAG and run:

```bash
merge_inputs=("$result_dir/${analysis_label}_par"{0,1,2}"_result.hdf5")
python -c 'import sys; from bilby.core.result import read_in_result_list; read_in_result_list(sys.argv[1:], invalid="error")' "${merge_inputs[@]}"
```

Use the indices configured for that run. If the check fails, label any
page made from a surviving chain with its chain index. Use the verified
merged HDF5 for a complete run. Retry only the
PESummary node. Use a short `--labels` value since PESummary repeats it in
HTML filenames.

- For `--NRSur_fits`, transfer both `NRSur7dq4_v1.0.h5` and
  `NRSur7dq4Remnant_v1.0.h5`. Set `LAL_DATA_PATH` to their directory as
  seen by the worker. Pass the transferred PSD and calibration files to
  `--psd` and `--calibration` using their worker paths.
- If an older reader raises a complex-versus-float error in the redshift
  conversion, check the complex matched-filter SNRs in
  `injection_parameters`. In a copy for PESummary, store the real part at the
  original key, the magnitude at `<key>_abs`, and the phase in radians at
  `<key>_angle`. Check that magnitude and phase reconstruct each original SNR
  and that every posterior column and the log Bayes factor match the Bilby file.
- For a SEOBNRv5PHM page, older PESummary versions can fail during
  `--NRSur_fits` when looking up the approximant in LALSimulation. To show
  the sampled posterior without recalculating remnant properties, remove
  that flag and the two spin-evolution flags and add `--disable_remnant`.
- For an SG injection, the reader can also fail with `must be real number,
  not dict`. Compare each element of `injection_parameters/sine_gaussian_parameters/content/<i>`
  with the scalar injection fields `sine_gaussian_<i>_<parameter>`. If every
  injected value is present and equal, remove the nested group from the
  PESummary copy. Load the copy with the page's container and verify the
  posterior sample count before resubmitting.
- For CBC + SG pages, if `multipole_snr` fails reading the PSD's `delta_f`,
  omit `--calculate_multipole_snr` from the page retry. The detector, CBC,
  and SG SNRs computed during sampling are available in the result.

The generated recovery configs use `nlive=2000` for the baseline CBC run.
Coherent and incoherent configurations use `nlive=2500` for one recovered SG
and `nlive=3000` for two or more. A `coherent-independent` configuration adds
a further 500 live points, giving `nlive=3000` for one recovered SG and
`nlive=3500` for two or more.

Both launchers set `condor-job-priority=100` for `intrinsic` and
`intrinsic_mass_scaled`. Other recoveries keep the template priority.
Pass `--condor-job-priority N` to override either default. Check that the
generated node submit files carry the chosen priority, including merges.
For a staged intrinsic DAG, also pass `-priority 100` to `condor_submit_dag`.
Higher values give preference among your own eligible jobs on CIT.

Monitor all active Bilby run roots discovered in your Condor queue:

```
python "$MONITOR"
```

Pass a run root to inspect only that workflow, for example:

```
python "$MONITOR" "$HOME/public_html/GW231123/t_Student/Runs"
```

## Real Runs

GW231123 NRsur baseline:

```
python "$REAL" --event GW231123 --likelihood gaussian --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 1 SG (coherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 1 --sine-gaussian-mode coherent --maxmcmc "$MAXMCMC"
```

### Coherent SG amplitude options

Both recovery launchers support four amplitude parametrizations. Keep
`--sine-gaussian-mode coherent` for the common CBC sky and polarization.

| Amplitude | Runbook option | Distance dependence |
| --- | --- | --- |
| Independent physical hrss | `--sg-integration explicit` (default) | Only the CBC scales with distance. The one-SG `joint` mode integrates the same physical priors. |
| Relative strain norm | `--sg-integration epsilon` | One SG scales with the CBC norm, including its dependence on the binary parameters. |
| Intrinsic coefficient | `--sg-integration intrinsic` | The CBC and every SG share one inverse distance. Each SG has its own fixed template normalization. |
| Intrinsic mass-scaled coefficient | `--sg-integration intrinsic_mass_scaled` | The CBC and each SG share the factor $GM_{\rm det}/(c^2 d_L)$. |

For any positive number of coherent SGs, `intrinsic` uses

$$
h = \frac{1}{D_L}\left[H_{\rm CBC} + \sum_i \epsilon_i H_{{\rm SG},i}\right],
\qquad
h_{{\rm rss},i} = \frac{10^{-20}\,\epsilon_i}{D_L/\mathrm{Mpc}}\,\mathrm{Hz}^{-1/2}.
$$

The templates inside the brackets are distance independent. Each SG has
one amplitude, the dimensionless `sine_gaussian_i_intrinsic_epsilon`.
The fixed template normalization means that $\epsilon_i=1$ gives a
per-polarization hrss of $10^{-23}\,\mathrm{Hz}^{-1/2}$ at 1 Gpc and
half that value at 2 Gpc. Bilby derives hrss from the coefficient and
distance. A second free amplitude multiplying the same template would
be degenerate with $\epsilon_i$. By default Bilby integrates over distance
and the phase of SG 0 and samples the remaining phases. The posterior
includes each physical hrss.

#### Intrinsic mass-scaled amplitude

Use `--sg-integration intrinsic_mass_scaled` or set `sg_mode` to
`intrinsic_mass_scaled` in `extra-likelihood-kwargs`. Give each coherent
SG a `sine_gaussian_i_mass_scaled_epsilon` prior. This coefficient
replaces the amplitude. It is the zero-phase plus-polarization peak in
units of the binary's gravitational radius divided by luminosity distance.

$$
h = \frac{GM_{\rm det}}{c^2 d_L}
    \left[\hat h_{\rm CBC}+\sum_i\epsilon_i^M\hat h_{{\rm SG},i}\right],
\qquad
h_{{\rm rss},i}=\epsilon_i^M\frac{GM_{\rm det}}{c^2 d_L}
 \sqrt{\frac{Q_i(1+e^{-Q_i^2})}{4\sqrt{\pi}\,f_i}}.
$$

The CBC generator already includes its amplitude scale. Bilby uses the
detector-frame total mass $M_{\rm det}=m_1+m_2$ for the SG and leaves
the CBC unchanged. The square root is the time-domain norm of the
unit-peak Gaussian-windowed cosine with $\tau_i=Q_i/(\sqrt{2}\pi f_i)$.
We retain the existing equal per-polarization hrss and frequency-domain
phase rotation, including at low $Q$. The coefficient sets the reference
peak before phase rotation. It is neither an SNR ratio nor a bound on
the relative SG power.

At fixed mass and SG shape, divide the old intrinsic bounds or Gaussian
standard deviation by $K=h_{\rm rss}(\epsilon^M=1)/h_{\rm rss}(\epsilon^{\rm int}=1)$
to match the physical prior. At $M_{\rm det}=293.916\,M_\odot$,
$Q=6.5$ and $f=54$ Hz, $K\simeq183$. The examples below roughly match
the earlier scales at that reference point. A fixed prior on $\epsilon^M$
changes the physical prior across masses and shapes. For example, at
fixed $\epsilon^M$ and distance a larger mass or longer burst generally
gives a larger hrss. Check the implied SG SNR distribution before choosing
a scale. Keep the CBC-only comparison at the same distance prior.

```bash
common=(--likelihood gaussian --sine-gaussian-mode coherent --num-sine-gaussians 1
        --sg-integration intrinsic_mass_scaled --sg-marginalize all --sg-order 24 --dry-run)
python "$REAL" --event GW231123 "${common[@]}" --sg-bounds 0 0.05
python "$INJ" --base-dir "$BASE" --injection-noise zero-gaussian "${common[@]}" --sg-prior Quadratures --sg-sigma 0.01
```

Both launchers accept either prior and any positive number of shared-sky
SGs. The injection waveform is unchanged. Check `sg_mode`, `sg_integrated`
and `sg_amplitude_prior` in the likelihood metadata. The posterior includes
the physical hrss for each SG.

#### Intrinsic amplitude priors

Both intrinsic modes default to **Uniform**. The independent
hrss and relative norm options retain their previous defaults. The prior
selection affects recovery only. Choose the bounds or scale explicitly.
The numerical values below are examples for the original `intrinsic` mode.

| Recovery arguments | Prior per SG |
| --- | --- |
| `--sg-bounds 0 10` or `--sg-prior Uniform --sg-bounds 0 10` | Independent uniform coefficients on $[0,10]$. The lower bound can be zero. |
| `--sg-prior Quadratures --sg-sigma 2` | Independent $x_i,y_i\sim\mathcal N(0,\sigma^2)$ with $\sigma=2$ per component. No amplitude cut. |
| `--sg-prior LogUniform --sg-bounds 0.1 1000` | Previous intrinsic prior. The first coefficient is log-uniform on these bounds and each subsequent one is conditionally log-uniform up to the preceding coefficient. |

When replaying earlier intrinsic commands, add `--sg-prior LogUniform`
to reproduce their prior. Saved prior files already specify the distribution.
The bounds $[0.1,1000]$ correspond to the old physical hrss limits at 1 Gpc only.
For Uniform and Quadratures the SG labels are exchangeable. No amplitude
ordering is imposed.

```bash
common=(--likelihood gaussian --sine-gaussian-mode coherent --num-sine-gaussians 3
        --sg-integration intrinsic --sg-order 24 --sg-marginalize all --dry-run)
python "$REAL" --event GW231123 "${common[@]}" --sg-bounds 0 10
python "$INJ" --base-dir "$BASE" --injection-noise zero-gaussian "${common[@]}" --sg-bounds 0 10
python "$REAL" --event GW231123 "${common[@]}" --sg-prior Quadratures --sg-sigma 2
python "$INJ" --base-dir "$BASE" --injection-noise zero-gaussian "${common[@]}" --sg-prior Quadratures --sg-sigma 2
```

For a hand-written Bilby Pipe INI, use `likelihood-type=JointCBCSGTransient`,
`frequency-domain-source-model=bilby.gw.source.cbc_plus_sine_gaussians`
and `extra-likelihood-kwargs={'sg_mode': 'intrinsic', 'sg_marginalize': 'all', 'sg_order': 24}`.
Disable native marginalizations. Replace each independent hrss prior with
the corresponding indexed coefficient prior, starting at index 0. Leave
the conversion and generation functions at their defaults or use the
functions written by the runbook. For example, set
`sine_gaussian_0_intrinsic_epsilon = Uniform(minimum=0, maximum=10)`
or `sine_gaussian_0_intrinsic_epsilon = bilby.gw.prior.Quadratures(sigma=2)`.
Pair Quadratures with independent uniform phases on $[-\pi,\pi]$ for every SG.

#### GW231123 intrinsic CBC+1SG runs of 31 December 2026

We fit the H1 and L1 data with NRSur7dq4 and one coherent SG sharing
the CBC sky and distance. Each row below uses the observed strain
(`real`), the archived maximum-likelihood CBC-only injection in zero
noise (`zero`) and that injection in Gaussian noise (`gauss351522`).
The four recoveries for each data set use identical detector strain.
The SG enters only in recovery.

| Manifest variant | Intrinsic amplitude arguments | Distance prior |
| --- | --- | --- |
| `Uniform_USF` | `--sg-prior Uniform --sg-bounds 0 10` | UniformSourceFrame, Planck15 |
| `Quadratures_USF` | `--sg-prior Quadratures --sg-sigma 2` | UniformSourceFrame, Planck15 |
| `Uniform_flatDL` | `--sg-prior Uniform --sg-bounds 0 10` | Uniform in luminosity distance |
| `Quadratures_flatDL` | `--sg-prior Quadratures --sg-sigma 2` | Uniform in luminosity distance |

Use the following recovery options with one row's amplitude arguments.

```bash
--likelihood gaussian --sine-gaussian-mode coherent --num-sine-gaussians 1 \
--sg-integration intrinsic --sg-marginalize all --sg-order 24
```

Both distance priors cover 10 to 20,000 Mpc. For a fresh flat-distance
recovery replace only the distance entry in a copy of the recovery
prior before creating the data dump.

```python
luminosity_distance = Uniform(name='luminosity_distance', minimum=10.0, maximum=20000.0, unit='Mpc')
```

The joint likelihood integrates distance, intrinsic amplitude and SG
phase. Leave Bilby’s native marginalizations off. Keep the 20–448 Hz
band and three independent Dynesty chains per analysis with 2,500 live
points, `naccept=60`, `maxmcmc=5000`, `npool=8` and `dlogz=0.1`.

To replay one of the 36 chains on CIT, choose a data set, variant and
zero-based chain index. Use a fresh `REPLAY` directory in an eight-CPU
allocation. The saved INI and dump together fix the recovery priors,
calibration and detector data. Regenerating noise from a seed alone
does not guarantee the same strain.

```bash
campaign="$HOME/public_html/GW231123/sine_gaussians/Runs_intrinsic_20261231"
manifest="$campaign/launch_manifest.json"
data=zero
variant=Quadratures_USF
chain=0
row=$(jq -ce --arg d "$data" --arg v "$variant" \
  '.runs[] | select(.data==$d and .variant==$v)' "$manifest")
cell=$(jq -er '.cell' <<< "$row")
seed=$(jq -er ".seeds[$chain]" <<< "$row")
image=$(jq -er '.image' "$manifest")
ini=$(jq -er '.ini' "$cell/staging.json")
dump=$(jq -er '.dump' "$cell/staging.json")
mkdir "${REPLAY:?choose a fresh output directory}" && (
  cd "$REPLAY" || exit 1
  apptainer exec --cleanenv --bind /home:/home \
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1 \
    "/osdf/${image#osdf:///}" bilby_pipe_analysis "$ini" \
    --outdir out --label replay --data-dump-file "$dump" \
    --detectors H1 --detectors L1 --sampler dynesty --sampling-seed "$seed"
)
```

Check each chain and the merged result separately. Use the CBC-only
reference with the same strain and distance prior when computing a
Bayes factor. The four prior choices define separate models. Never sum
their evidences.

#### Marginalization with a common distance

Both launchers accept `--sg-marginalize` with either intrinsic mode.
The INI equivalent is `sg_marginalize` in `extra-likelihood-kwargs`.

| Selection | Parameters integrated out |
| --- | --- |
| `explicit` | None |
| `distance`, `amplitude`, `phase` | One group, respectively the common distance, every intrinsic coefficient, or every SG phase |
| `distance_amplitude`, `distance_phase`, `amplitude_phase` | Both named groups |
| `all` | Distance, all intrinsic coefficients and all SG phases ($1+2N$ parameters) |

For example, to integrate all three parameters for one SG, add the following
to either the real-data or the CBC-only injection recovery command.

```bash
--likelihood gaussian --sine-gaussian-mode coherent --num-sine-gaussians 1 \
--sg-integration intrinsic --sg-bounds 0 10 --sg-marginalize all --sg-order 24
```

To sample only the SG phases within this block, use
`--sg-marginalize distance_amplitude`. The likelihood still averages over
the coefficient and distance priors. The posterior reconstructs both
quantities and the corresponding physical hrss. SG frequencies, quality factors
and time offsets, CBC coalescence time and orbital phase remain sampled.

**Quadratures** uses $\epsilon_i e^{i\phi_i}=x_i+i y_i$. In polar
coordinates the radius has density
$p(\epsilon_i)=\epsilon_i\exp[-\epsilon_i^2/(2\sigma^2)]/\sigma^2$ for
$\epsilon_i\geq0$. With `all` or `amplitude_phase`, Bilby evaluates the
normalized Gaussian integral over all $2N$ components analytically,
including every overlap and the determinant factor. The `all` setting
leaves a one-dimensional distance integral controlled by `--sg-order`.
Reconstruction draws the distance if integrated and then draws the
correlated Gaussian components at that distance. Both settings omit
`--sg-points`. If phases are sampled while radii are integrated, the
integral uses Sobol points even for one SG.

For **Uniform** and **LogUniform**, the uniform phase of SG 0 can be integrated
analytically at fixed values of all the other parameters. For one SG, Bilby integrates the selected
scales by Gauss–Legendre quadrature (`--sg-order` per panel) and draws
continuous posterior values by rejection sampling and a conditional von
Mises draw for the phase.

Outside the analytic Quadratures case, marginalizing amplitudes or phases
for multiple SGs uses a fixed scrambled
Sobol sequence for the remaining integral, including distance if selected.
The network inner products include every CBC–SG and SG–SG overlap. The
coefficient transform uses the selected priors above. Posterior
reconstruction resamples joint importance weights with a fresh scramble
and draws the first phase conditionally when integrated.

The Sobol integral is approximate. Broad independent Uniform priors can
give very few points with all amplitudes near zero. Use `--sg-points` (`sg_points` in
the INI, a power of two, default 65536) to control its resolution. Check
`likelihood.sg_quadrature_diagnostics(parameters)` at representative
points. It reports the change in log likelihood from half to all points
and the effective number of weighted points. Compare with larger budgets
before interpreting evidences. A small change alone cannot rule out a
missed narrow mode. If convergence is poor, leave more parameters sampled.

### Coherent CBC and one SG with marginalization

The following recovery options work with both launchers. Use the same CBC
and SG shape priors in every bin. The example uses the default 2,000 live
points plus 500 for the coherent SG. Remove `--dry-run` to submit.

```bash
sg_recovery_pair() {
  local common=(--likelihood gaussian --num-sine-gaussians 1 --sine-gaussian-mode coherent
                --maxmcmc "$MAXMCMC" --dry-run)
  python "$REAL" --event GW231123 "${common[@]}" "$@" || return
  python "$INJ" --base-dir "$BASE" --label-prefix GW231123_maxl_zero \
    --injection-noise zero-gaussian "${common[@]}" "$@"
}

# Original amplitude prior. Each pair of limits selects one partial integral.
sg_recovery_pair --sg-integration joint --sg-order 20 --sg-partition epsilon --sg-bounds 0 0.5
sg_recovery_pair --sg-integration joint --sg-order 20 --sg-partition epsilon --sg-bounds 0.5 inf

# Sample a log-uniform SG/CBC amplitude ratio with two alternative priors.
sg_recovery_pair --sg-integration epsilon --sg-order 24 --sg-bounds 0.001 2
sg_recovery_pair --sg-integration epsilon --sg-order 24 --sg-bounds 0.001 0.5

# An independent partition of the original evidence by SG network optimal SNR.
edges=(0 2 6 12 18 24 inf)
for ((i=0; i<6; i++)); do
  sg_recovery_pair --sg-integration joint --sg-order 20 --sg-partition snr \
    --sg-bounds "${edges[i]}" "${edges[i+1]}" || break
done
```

The injection launcher reads the MaxL sample from the local GW231123 LVK
posterior described below. Keep the injection SG count at zero for a CBC-only
injection. For a comparison with an archived analysis, check the strain,
PSDs, frequency masks, calibration, start times and injection before comparing
evidences. A fresh data-generation step can differ from the archive.

With `--sg-integration joint`, Bilby integrates over luminosity distance,
physical SG hrss and SG phase. Omit the partition and bounds for the full
integral. The `distance` and `sg_phase` modes integrate only the named
parameter. The `explicit` mode samples all three. The partition and direct
epsilon modes require one shared-sky coherent SG and a Gaussian likelihood.

Epsilon is the ratio of SG to CBC strain norms in the common analysis band
(20–448 Hz here). Each squared norm sums the squared magnitudes of both
polarizations before detector projection. The SNR cut uses only the SG,
after projection and calibration, with the detector PSDs. Bins include
their lower limit and exclude their upper limit. The final bin extends to
the support of the original hrss prior.

In `epsilon` mode, `sg_epsilon` replaces the independent hrss prior.
Distance and SG phase are marginalized. Bilby reconstructs the physical
hrss alongside the distance and phase. A direct prior with an upper bound
of 0.5 has a different normalization and support from the low-epsilon bin.

For each data set, verify all three chains and the merge in each bin.
Average the three **linear** evidences per bin. The partial integrals already
include the original prior density. Sum the bins within each partition
without an extra prior-mass factor. In log space use
`logsumexp(logZ_chains, axis=1) - log(3)` followed by `logsumexp(logZ_bins)`.
Weight each posterior by its fraction of the total evidence. The two
partitions independently estimate the same evidence. Report each direct
epsilon prior separately.

#### Replaying an archived recovery

The 25 December 2026 zero-noise campaign uses the archived CBC-only
injection in `inputs/NRSur_maxL_injection.json`. Taking the maximum of a
different local posterior may select a different injection. The campaign
manifest records the data set, settings, three sampling seeds and image.
Each run's `staging.json` identifies the archived strain, the CBC reference,
the complete INI and the data dump. The dump contains the recovery priors.
Use the dump and INI from the same directory.

For example, to replay the first low-epsilon chain in an allocated eight-CPU
slot on CIT, set `REPLAY` to a new output directory under your home directory.

```bash
campaign="$HOME/public_html/GW231123/sine_gaussians/Runs_sg_partitions_20261225"
manifest="$campaign/launch_manifest.json"
row=$(jq -ce '.runs[] | select(.data=="zero" and .variant=="epslt05")' "$manifest")
cell=$(jq -r '.cell' <<< "$row")
seed=$(jq -r '.seeds[0]' <<< "$row")
image=$(jq -r '.image' "$manifest")
ini=$(jq -r '.ini' "$cell/staging.json")
dump=$(jq -r '.dump' "$cell/staging.json")
mkdir "${REPLAY:?choose a fresh output directory}" && (
  cd "$REPLAY" || exit 1
  apptainer exec --cleanenv --bind /home:/home \
    --env OMP_NUM_THREADS=1,OPENBLAS_NUM_THREADS=1,MKL_NUM_THREADS=1 \
    "/osdf/${image#osdf:///}" bilby_pipe_analysis "$ini" \
    --outdir out --label replay --data-dump-file "$dump" \
    --detectors H1 --detectors L1 --sampler dynesty --sampling-seed "$seed"
)
```

For completed results, use one merged result per bin after checking the
three chains. The following example accepts one data set and partition at
a time and stops on a missing result or an inconsistent merge.

```bash
python - "$manifest" zero snr <<'PY'
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from scipy.special import logsumexp

manifest, data, kind = sys.argv[1:]
edges = {"epsilon": [0, 0.5, np.inf], "snr": [0, 2, 6, 12, 18, 24, np.inf]}[kind]
runs = json.loads(Path(manifest).read_text())["runs"]
bins = {}
noise = []
for run in runs:
    settings = run["settings"]
    if run["data"] != data or settings.get("sg_partition") != kind:
        continue
    limits = settings.get("sg_lower", 0), settings.get("sg_upper", np.inf)
    assert limits not in bins
    values = []
    for suffix in ("par0", "par1", "par2", "merge"):
        result, = (Path(run["cell"]) / "out/result").glob(f"*_{suffix}_result.hdf5")
        with h5py.File(result) as f:
            assert len(f["posterior"]["luminosity_distance"]) > 0
            values.append(f["log_evidence"][()])
            noise.append(f["log_noise_evidence"][()])
    np.testing.assert_allclose(values[3], logsumexp(values[:3]) - np.log(3), rtol=0, atol=1e-6)
    bins[limits] = values[3]

assert set(bins) == set(zip(edges, edges[1:]))
assert np.ptp(noise) < 1e-6
log_z = logsumexp(list(bins.values()))
print("ln Z", log_z, "ln B against noise", log_z - noise[0])
for limits, value in sorted(bins.items()):
    print(limits, "posterior probability", np.exp(value - log_z))
PY
```

GW231123 NRsur + 2 SG (coherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 2 --sine-gaussian-mode coherent --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 3 SG (coherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 3 --sine-gaussian-mode coherent --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 1 SG (coherent, independently localized):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 1 --sine-gaussian-mode coherent-independent --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 2 SG (coherent, independently localized):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 2 --sine-gaussian-mode coherent-independent --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 3 SG (coherent, independently localized):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 3 --sine-gaussian-mode coherent-independent --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 1 SG in H1 (incoherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 1 --sine-gaussian-mode incoherent --incoherent-detectors H1 --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 1 SG in L1 (incoherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 1 --sine-gaussian-mode incoherent --incoherent-detectors L1 --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 1 SG in H1 + 1 SG in L1 (incoherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 2 --sine-gaussian-mode incoherent --incoherent-sg-counts H1=1 L1=1 --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 2 SG in H1 (incoherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 2 --sine-gaussian-mode incoherent --incoherent-detectors H1 --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 2 SG in L1 (incoherent):

```
python "$REAL" --event GW231123 --likelihood gaussian --num-sine-gaussians 2 --sine-gaussian-mode incoherent --incoherent-detectors L1 --maxmcmc "$MAXMCMC"
```

## Completed GW231123 L1 incoherent SG convergence check (2026-11-13)

The original `gaussian_sg_incoherent_L1x1` run and its independent
`gaussian_sg_incoherent_L1x1_extra` run each supplied three finished
`par0`–`par2` chains. Both used the same data, prior, model, `nlive=2500`,
and `maxmcmc=5000`. The extra run set `sampling-seed=20261101`; the original
used the default seed. The extra run's merged log Bayes factor against noise
is 179.81578144826926.

A separate six-chain result was produced with `bilby_result --merge` using the
six `*_par?_result.hdf5` inputs and the original Bilby container
(`bilby=0.1.0.dev5608+ga8b49d109`). It contains 113,997 posterior samples;
log evidence is 713945.4011870716, and log Bayes factor against noise is
179.82323072466534. This is the official L1-only incoherent-SG result used in
the GW231123 manuscript table, Figure 7 and the Bayes-factor/posterior atlas.
The official Bilby merged result was published on CIT on 15 November 2026:

```
/home/gregorio.carullo/public_html/GW231123/sine_gaussians/Runs_new_priors/gaussian_sg_incoherent_L1x1_6chains/result/GW231123_t_Student_gaussian_sg_incoherent_L1x1_6chains_result.hdf5
```

The published file is byte-identical to the original six-chain merge, with
verified SHA-256
`83962a78fbda1569ddbe4c3f1ac4dbc171fa3b862e5a526c04bdd22335d72cfd`.
The per-chain high-amplitude SG fractions (defined by
`log10(sine_gaussian_0_L1_hrss) > -22.9`) are 3.1%, 52.4%, 3.0%, 32.9%, 2.4%,
and 14.5% for original par0–2 and extra par0–2, respectively. These mode
weights have not converged, so the paper explicitly flags the convergence
limitation. The nine-panel appendix comparison is
`Figures/Results/Fig 14_convergence_incoherent_L1x1_6chains.pdf` in the
manuscript repository; the bottom row shows the original three-chain merge,
the extra three-chain merge, and the official six-chain merge.

## SG-only runs (no CBC)

Add `--sg-only` to a real-data SG command, for example:

```
python "$REAL" --event GW231123 --likelihood gaussian --sg-only \
  --num-sine-gaussians 1 --sine-gaussian-mode coherent \
  --maxmcmc "$MAXMCMC"
```

The launcher selects the official branch image from
`container_creation/container_images.json`. Publish that image after updating
the official Bilby, bilby_pipe, and PESummary checkouts.

This uses `bilby.gw.source.sine_gaussians`, with an exactly zero CBC and no
CBC waveform evaluation. Masses, spins, distance, inclination and CBC phase
are absent from the priors. The sky/polarization and reference-time priors,
SG offsets, data, PSDs, calibration settings and sampler settings are retained.
In particular, the reference time is **not fixed**: doing that would change
the SG arrival-time prior. Detector-local runs retain the sky/time variables
used by their existing detector-delay convention, even if some are unmeasured.

Without a CBC, `coherent-independent` maps to `coherent`, and CBC approximant
variants are redundant. The option rejects an explicit waveform approximant.
The canonical SG-only model uses the common-sky reference-time convention;
it does not retain an additional, unphysical CBC sky to shift that time prior.
Single-detector coherent and detector-local SG models remain distinct because
the former projects the source amplitude through antenna patterns and the
latter puts its amplitude prior directly on detector strain.

Output names contain `_sg_only_`, leaving CBC+SG results untouched. Automatic
CBC-specific PESummary pages and waveform plots are disabled; use generic
PESummary post-processing for these results. Posterior SNRs are retained,
including zero CBC component SNRs.
Calibration is retained, not removed by the summary-page `recalib*` filter.

## Single-detector Runs

`--detectors` selects the detectors that are analysed, not just the ones used
to build detector-dependent nu priors. A single detector cannot triangulate, so
those runs are switched to `reference-frame=sky` and `time-reference=<detector>`
and sample `ra`/`dec` directly. Labels, output directories, and ini/prior
filenames gain a `_<DETECTOR>only` suffix.

Prefer this over `coherence-test`, which does produce per-detector analyses but
forces every sub-run to share the network run's prior file. Separate
submissions are needed whenever a single-detector run wants its own bounds.

GW231123 NRsur in L1 only:

```
python "$REAL" --event GW231123 --likelihood gaussian --detectors L1 --prior-template "$L1_PRIOR" --maxmcmc "$MAXMCMC"
```

GW231123 NRsur + 1 SG (coherent) in H1 only:

```
python "$REAL" --event GW231123 --likelihood gaussian --detectors H1 --num-sine-gaussians 1 --sine-gaussian-mode coherent --maxmcmc "$MAXMCMC"
```

The L1-only command uses the dedicated `GW231123_L1_template.prior`, whose mass
bounds are wider than the network prior.

## Injections

For `coherent-independent` injections, the SG component values are taken from
the `coherent` count entries in `$SG_JSON`; the shared injected `ra`, `dec`, and
`psi` are taken from its `coherent-independent` object.

Inject: GW231123-maxL NRsur | Recover: NRsur | Zero Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_maxl_nrsur_rec_nrsur_zero_gaussian \
  --injection-noise zero-gaussian \
  --likelihood gaussian \
  --maxmcmc "$MAXMCMC"
```

Inject: GW231123-maxL NRsur | Recover: NRsur | Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_maxl_nrsur_rec_nrsur_gaussian_noise \
  --injection-noise gaussian \
  --likelihood gaussian \
  --maxmcmc "$MAXMCMC"
```

Inject: GW231123 NRsur + 2 SG (coherent) | Recover: NRsur | Zero Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_inj_coherent2_rec_nrsur_zero_gaussian \
  --injection-noise zero-gaussian \
  --likelihood gaussian \
  --injection-num-sine-gaussians 2 \
  --injection-sine-gaussian-mode coherent \
  --maxmcmc "$MAXMCMC"
```

Inject: GW231123 NRsur + 1 SG (coherent) | Recover: NRsur + 1 SG (coherent) | Zero Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_inj_coherent1_rec_coherent1_zero_gaussian \
  --injection-noise zero-gaussian \
  --likelihood gaussian \
  --injection-num-sine-gaussians 1 \
  --injection-sine-gaussian-mode coherent \
  --num-sine-gaussians 1 \
  --sine-gaussian-mode coherent \
  --maxmcmc "$MAXMCMC"
```

Inject: GW231123 NRsur + 2 SG (coherent, independently localized) | Recover: NRsur | Zero Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_inj_coherent_independent2_rec_nrsur_zero_gaussian \
  --injection-noise zero-gaussian \
  --likelihood gaussian \
  --injection-num-sine-gaussians 2 \
  --injection-sine-gaussian-mode coherent-independent \
  --maxmcmc "$MAXMCMC"
```

Inject: GW231123 NRsur + 1 SG (coherent, independently localized) | Recover: NRsur + 1 SG (coherent, independently localized) | Zero Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_inj_coherent_independent1_rec_coherent_independent1_zero_gaussian \
  --injection-noise zero-gaussian \
  --likelihood gaussian \
  --injection-num-sine-gaussians 1 \
  --injection-sine-gaussian-mode coherent-independent \
  --num-sine-gaussians 1 \
  --sine-gaussian-mode coherent-independent \
  --maxmcmc "$MAXMCMC"
```

Inject: GW231123-maxL NRsur + 1 SG in H1 (incoherent) | Recover: NRsur | Zero Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_inj_h1x1_rec_nrsur_zero_gaussian \
  --injection-noise zero-gaussian \
  --likelihood gaussian \
  --injection-num-sine-gaussians 1 \
  --injection-sine-gaussian-mode incoherent \
  --injection-incoherent-detectors H1 \
  --maxmcmc "$MAXMCMC"
```

Inject: GW231123 NRsur + 1 SG in H1 + 1 SG in L1 (incoherent) | Recover: NRsur | Zero Gaussian noise:

```
python "$INJ" \
  --base-dir "$BASE" \
  --label-prefix GW231123_inj_h1x1_l1x1_rec_nrsur_zero_gaussian \
  --injection-noise zero-gaussian \
  --likelihood gaussian \
  --injection-num-sine-gaussians 2 \
  --injection-sine-gaussian-mode incoherent \
  --injection-incoherent-sg-counts H1=1 L1=1 \
  --maxmcmc "$MAXMCMC"
```
