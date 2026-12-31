# What do individual JWST G395H columns change across planets?

Can an atmosphere fitted to broad bands and binned transit depths predict
the line structure inside the bins? Does that prediction repeat on another
transit? A second question concerns the research process. Can an agent
learn from a failed prediction on one system and improve its tests on
another at the same computational cost?

This is an open [MCEG study](mceg/studies/survey.yaml). The first
[WASP-39 b demonstration](wasp39/README.md) scored the within-bin
structure of one public G395H transit after locking predictions from
the bin means and auxiliary spectra. The conditional predictions for
water, CO₂ and CO passed on the Tada reduction with SOSS. The CO
update weakened on another extraction. Matching wavelength intervals
and swapping error bars showed that both values and weights matter.
The tests below on new visits and other hosts remain open.

The Git tag `wasp39b-g395h-v1` preserves this first comparison.
The [MCEG release](mceg/wasp39_release.json) covers only the
[WASP-39 b pilot](mceg/studies/wasp39.yaml), including its original
forecast decision and subsequent numerical checks.

The [HAT-P-11 b experiment](hatp11b/README.md) ended at its stopping rule.
The lower 95% power bound was 35.7% against an 80% requirement. The
held-out G395H transit remains unopened. The observed difference in
predictive scores is unknown. The tag `hatp11b-g395h-v1` and the
[MCEG release](mceg/hatp11b_release.json) preserve the training results,
six forecasts by digest, the diagnostic failures and the decision to defer.

## Select by coverage before inspecting molecular results

The [2026-12-30 inventory](candidates.csv) starts with 71 planets and 109
G395H observations marked `Transit` and `Archived` by
[TrExoLiSTS](https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/trexolists.html).
For each observing mode, [inventory.py](inventory.py) requires one matching
[MAST](https://archive.stsci.edu/vo/mast_services.html) JWST level-3 record
by program and observation, with `PUBLIC` access. It checks the S1600A1 slit
and grating for G395H. Space-separated IDs are observations. An unmatched
ID needs review. A public record alone cannot establish data quality,
independent visits or the availability of per-column depths and covariance.

| Public metadata match | Planets | Hosts | G395H observations | Planets with multiple G395H observations |
|---|---:|---:|---:|---:|
| G395H | 66 | 53 | 95 | 21 |
| G395H and SOSS | 38 | 32 | 54 | 11 |
| G395H, SOSS and LRS | 11 | 11 | 17 | 3 |

1. Use WASP-107 b for retrospective development and [WASP-39 b](wasp39/README.md)
   for transfer of the implementation. Check the depth convention, bin edges,
   response and noise model before interpreting any comparison.
2. Audit HAT-P-11 b, TOI-270 d and K2-18 b first for repeatability. They
   have two, two and five matching G395H observations respectively, plus
   SOSS and LRS. Reconcile times, failed segments, prior access, products,
   stellar activity and overlap. Treat each alternative extraction as a
   sensitivity check on the same photons. Keep a reason for each exclusion.
   The [HAT-P-11 b audit](hatp11b/eligibility.md) identified two separate
   transits. Its [stopping rule](hatp11b/design.md) applies only to that host.
3. Use G395H plus SOSS as the main survey. Assess adding LRS within its
   subset. Keep NIRCam, PRISM and phase curves in separate extensions.
   Split by host before training or tuning. Reserve entire visits within
   eligible systems for repeat tests. Log prior knowledge of public results.

## Compare the same measurements four ways

| G395H sampling | G395H only | With the same SOSS visit set |
|---|---|---|
| Binned depths | B | B + S |
| Individual detector columns | N | N + S |

Use identical native depths, support, atmospheric priors and nuisance models
within each pair. Keep the optical line-spread function fixed. Compute the
line-by-line ExoJAX spectrum on CUDA, integrate stellar photons through the
response of each pixel, then apply the same bin matrix to depths and model.
Start at nominal R = 300. Check R = 100, 600, shifted edges and published
bins. Keep detector gaps and bad pixels explicit. Compare two other changes
separately when available, binning before the light-curve fit and switching
reductions. [Carter et al.](https://www.nature.com/articles/s41550-024-02292-x)
illustrate why the stage of binning matters for WASP-39 b.

For gas g, let L(D) be the log Bayes factor for including g over omitting
it on the same D. Start with H2O, CO, CO2, CH4 and SO2. Share priors on
common parameters and record the abundance prior and chemical constraints.

- D0 = L(N) − L(B) measures the update from the columns alone.
- DS = L(N + S) − L(B + S) measures the update after adding SOSS.
- DS − D0 measures how wider coverage changes that update on the same planet.
  Repeat by adding LRS to both wide fits on the matched subset.

For exact linear bins and a coherent model, DS is the log ratio of the two
models' predictions for the extra contrasts conditional on B and S.
For fixed Gaussian noise use the joint compression A = diag(Bin, I) and
covariance A C Aᵀ. Integrate shared latent parameters consistently across
the two terms. Never multiply a native likelihood by its own binned likelihood.
Compare gas log Bayes factors across samplings. Raw evidences for different
data vectors have different normalizations.

Report the changes alongside log abundance shifts, intervals, numerical
replicates, residual checks and independent predictive scores. Keep failed
fits and weakly identified cases visible. Test false alarms with gas-free
injections, recovery at known abundances, and sensitivity to wavelength,
stellar contamination, clouds, offsets and correlated noise. Check whether
the sign survives changes in the opacity grid and calibration. Account for
searching multiple gases and bins. Aggregate paired changes by planet with
host-level uncertainty, keeping visits and overlapping reductions grouped.
Limit population claims to the selected sample.

## Autonomous tests and method transfer

An independent preparation step supplies the bin means and covariance
while withholding the native vector from the analyst. Before seeing fine
structure, fit B + S and save numerical predictions for
the withheld contrasts, competing explanations, controls, power and a
scorer. This conditional check uses the original transit. For an independent
test, lock a prediction on a separate eligible visit before reading it.
Register and verify each release separately in MCEG, log first access and
count an opened test once. Keep all reserved data closed until then.
Use `mceg state mceg/studies/survey.yaml --require-decision prediction/release`
to check the recorded rationale. The data loader must enforce access.

On development systems, let the agent pick the next discriminating test
under a fixed budget. For example, if a broad CH4 feature predicts absent
fine structure, compare a shifted wavelength solution, another extraction
and a competing absorber. Score preselected line positions and displaced
controls. Use OrthRAMP if a local projection can separate nuisance and gas
directions. Check promising directions with a nonlinear refit. Stop when
the alternatives cannot be distinguished at the calibrated sensitivity.

- **Short feedback.** Check ExoFamily first, then [ExoDepot](https://github.com/HajimeKawahara/exodepot).
  Pin the method, reproduce a small limit and reduce failures to synthetic
  fixtures. Record the repair or counterexample, validity range and MCEG
  evidence locally. Prepare a [reuse note](uses/joint_calibration.md) for the next system. Keep spectra,
  logs and tickets private. Share approved reusable material only.
- **Transfer test.** The [proposal coverage case](uses/coverage39.md)
  suggests simulating loss of effective samples under a competing
  atmosphere before opening another transit. Freeze the baseline and the revised method before the
  next host. Give both the same inputs and compute budget. Score both on the
  same held-out outcome in one release. Compare predictive log scores,
  injection false alarms, numerical failures and GPU hours. Report the
  effect of a repair on earlier targets separately from prospective tests.
- **Distillation.** After successful reuse on a different system, isolate the
  smallest stable operation with a reference calculation, failure cases,
  accuracy, derivatives where applicable and memory cost. A fixed finite-pixel
  response and its adjoint are candidates for ExoJAX. See the
  [accuracy and cost measurements](uses/response39.md). Keep observing recipes
  and selection rules in the survey. Prepare an ExoDepot `UPSTREAM.md` or
  extend the existing proposal. Record what the receiving library accepts
  and rerun the survey checks against it. ExoFamily stays independent of
  ExoDepot. Retaining a method in ExoDepot is a valid outcome.

## Share line tables across targets

Use the [private opacity store](STORAGE.md) to look up an exact grid
configuration, stage the arrays on the working disk or read them from the
archive, and verify their digests. Rebuild stellar and detector responses
for each new target. The guide also describes the WASP-39 b archive and
the local paths needed for MCEG verification.

## Reproduce the initial check

Use Python 3.12 in this directory and an ExoDepot checkout at
[`12c1553`](https://github.com/HajimeKawahara/exodepot/tree/12c15539560fb90d8191f21ef201cafa3f61c7e2).
Set `EXODEPOT` to the checkout path. The survey uses MCEG 0.5.0 with
symbolic support in [requirements.txt](requirements.txt). The WASP-39 b
freeze used 0.4.0. The historical WASP-107 b replay retains 0.3.2.
Both 0.3.2 and 0.4.0 verified its 53 pinned files and 12 goals.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pip check
.venv/bin/python -m mceg state mceg/studies/wasp39.yaml --verify mceg/wasp39_release.json
.venv/bin/python -m mceg state mceg/studies/hatp11b.yaml --verify mceg/hatp11b_release.json
.venv/bin/python -m mceg state mceg/studies/survey.yaml --require-deliverable investigation --require-decision pilot39/open39
.venv/bin/python -m mceg check mceg/contracts/joint.yaml --assessment check_joint --root .
.venv/bin/python -m mceg check mceg/contracts/posterior.yaml --assessment score39 --root .
.venv/bin/python wasp39/check_results.py
PYTHONPATH="$EXODEPOT/methods/conditional_spectra" .venv/bin/python check_joint.py
PYTHONPATH="$EXODEPOT" .venv/bin/python wasp39/check_risk.py
.venv/bin/python inventory.py > candidates-new.csv
```

[check_joint.py](check_joint.py) uses only the WASP-39 b wavelength grid and
synthetic vectors. See the [numerical assessment](mceg/contracts/joint.yaml)
and [scope of the result](uses/joint_calibration.md). The
[aggregate checks](wasp39/check_results.py) use only the standard library,
local source files and the recorded tables. They do not read observations.

## Read the Planetlib catalog

[Planetlib 0.0.1](https://github.com/HajimeKawahara/planetlib/blob/v0.0.1/pyproject.toml)
pins its reader to MCEG 0.2.3. Install it separately and pass only the
catalog files to the survey reader.

```sh
.venv/bin/python -m venv work/planetlib001/.venv
reader=work/planetlib001/.venv/bin/python
"$reader" -m pip install planetlib-mceg==0.0.1
"$reader" -m pip check
file=$("$reader" -c 'from importlib.resources import files; print(files("planetlib.catalog") / "radiation" / "spherical_transmission.yaml")')
.venv/bin/python -m mceg "$file"
```
