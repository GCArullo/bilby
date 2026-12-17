Configuration Protections
-------------------------

- `examples/gw_examples/production_configs/fogg-bilby-NRSur7dq4_cbc_plus_sine_gaussians.ini`
  is the original LVK configuration file. Do not edit it as part of runbook,
  prior, or generated-configuration updates.


Coupling instructions
---------------------

This repo will be used in concertation with another repo cloned in `/Users/g.carullo@bham.ac.uk/Repos/bilby_pipe_greg`. You can assume that when calling bilby_pipe, this bilby_pipe_greg version is used.


GWTC output locations
---------------------

- Store GWTC event results under
  `/home/gregorio.carullo/public_html/GWTC_parametric_noise/Runs/<event>`.
- When generating comparison pages between multiple runs for a GWTC event,
  store them under
  `/home/gregorio.carullo/public_html/GWTC_parametric_noise/Comparison_pages/<event>`.


PESummary comparison pages
--------------------------

- Plot all parameters, including parameters that are not shared by every run,
  unless explicitly instructed otherwise. Do not use
  `--exclude_unshared_parameters` by default.


Time-truncated analyses
-----------------------

For future tests that split a signal in time, use contiguous, non-overlapping
windows covering the full analysis interval. Include each sample exactly once,
from the first through the last. If any data must be excluded, record the
excluded interval and the reason.

Intentional sampler holds — 15 November 2026
-------------------------------------------

Keep all `parallel_bilby` engine and `sequince` workflows on hold until Gregorio
explicitly instructs their restart. Do not release, rescue or relaunch them
during routine run checks. This concerns the separate sampling engines, not
ordinary paper-sampler jobs using multiple workers or independent chains.
Preserve `UserRequestedHold = True` and `PeriodicRelease = False` on their DAG
managers and child jobs. The verified IDs and original release policies are in
`/home/gregorio.carullo/AI_tmp_files/sampler_holds_20261115/hold_manifest.json`
on CIT. Keep these personal instructions local; do not push this file.
