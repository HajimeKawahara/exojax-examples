# HAT-P-11 b repeat-transit experiment

The [eligibility review](eligibility.md) and [initial proposal](protocol.md)
precede this experiment. [design.md](design.md) specifies the operational
model, primary statistic, nulls, power test and stopping conditions.
[supplement.md](supplement.md) separates training sensitivities from the
registered comparison. The fitted proposals and spectra are private.
All paths below start at `transmission/survey`.

## Result

**Hold.** G2 remains unopened. The observed joint log predictive density
differences with and without SOSS, their difference and the paired LRS
extension are unmeasured. The [registration](../mceg/evidence/registration11.json)
binds all six predictive distributions to visit 04105001001. The
[release decision](../mceg/contracts/release11.yaml) selects `defer`.
Its presence in the study does not authorize access.

The first three integrations used 1,093,632 points for the same 17,664
synthetic pairs. The independent norm-five test exceeded 0.706004 nat
in 391 of 1,024 pairs. The one-sided 95% lower limit on power was 35.7%,
below the required 80%. The maximum nominal upper limit on false alarms
was 2.83%. Treating every under-supported null case as a hit raised
that bound to 36.5%. The 95th percentile of the range across independent
integrations was 0.551 nat, above 0.5. Comparing only the sign would
favor native sampling even for 76.4% of the flat null pairs.

The six-node quadrature check gave a lower power bound of 37.0% at its
own calibration cutoff. [precision.py](precision.py) separately examined
a fourth bank after the failed precision check. Adding 127,744 points
at the original fixed cutoff changed 14 individual classifications and
gave 389 hits. These checks use the original simulated observations.
Only the initial three-bank result enters the primary comparison.

The [training estimates](../mceg/evidence/training11.json) concern a
different quantity. Keeping columns changed the CO2 log Bayes factor by
−0.647 ± 0.009 nat on G1 alone and −0.428 ± 0.011 nat with SOSS. These
are numerical errors. Signs for some other gases change with bin edges.
The [forecast diagnostic](../uses/forecast11.md) tested a warning from
the earlier host. Well-supported integration of the fitted forecasts
can coexist with poor discrimination and unstable simulated refits.

The local Japanese report is `results/JWST_HATP11b_native_vs_binned_ja.pdf`.
The report trial `412f872797bc49909e6c61f29a4e9de5` produced SHA-256
`0dbc6840bada132f3d14619222d75614aecdd41fe85f2db2e8cf45fd848ce151`.
The report, observations, forecast arrays and trial store remain private.

## Frozen selection

The [study](../mceg/studies/hatp11b.yaml) closes the training comparison
and the pre-access decision. The multi-host survey remains open. The
following command checks the public selection without accessing observations.

```sh
.venv/bin/python -IB -m mceg state mceg/studies/hatp11b.yaml --verify mceg/hatp11b_release.json
```

## Verification on the analysis host

Use the `hatp11b-g395h-v1` tree and its original MCEG 0.5.0 environment
for the private checks below. The forecast and trial records bind the
original survey files, including `requirements.txt`. Do not update their
hashes when the active survey changes.

```sh
source hatp11b/env.sh
python -IB -m mceg state mceg/studies/survey.yaml --require-decision sample/cohort
python -IB -m mceg state mceg/studies/survey.yaml --require-decision sampling/estimator
python -IB -m mceg state mceg/studies/survey.yaml --require-decision prediction/release
JAX_PLATFORMS=cpu python -B hatp11b/audit.py --commands
JAX_PLATFORMS=cpu python -B hatp11b/audit.py --registration --trials --arrays
python -IB -m mceg state mceg/studies/wasp39.yaml --verify mceg/wasp39_release.json
python -B wasp39/check_results.py
```

A recorded decision can be a hold. [gate.py](gate.py) checks the selected
option, registered trial, active files, solver environment, visit roles,
reference support, calibration and previous access. The default loader
entry point `python -B hatp11b/release.py check` is a dry preflight.
Never replay a first-access event. The training loader allows G1, S and
M only. G2 has public metadata and a design derived from G1. Its raw
data, fluxes, errors, white light and bin means are excluded from training.

## Inputs and environment

Use Python 3.12.2 with the survey environment and
[these extra dependencies](requirements.txt). The separate
[Planetlib 0.0.1 reader](../README.md) provides the two definitions in
[check_physics.py](check_physics.py). The solver process uses MCEG 0.5.0.
Set `W39_RUNTIME` to a source bundle with ExoJAX
`21ad0c5f49fc3eae40acc3c5cab39f9a1b3b0aec` under `21ad0c5f/src` and
ExoDepot `12c15539560fb90d8191f21ef201cafa3f61c7e2` under `depot`.
The production computations used JAX 0.10.0 on a 40 GB A100, x64
enabled and highest matrix precision. The line arrays and stored pixel
spectra are float32. Use CPU JAX for the host-side checks and report.

Keep the original private `work/hatp11b` tree and its `trials` store
together. The catalog inputs are MAST segment and association metadata,
the pre-2022 NASA Exoplanet Archive query in `pre2022.json`, and the
NIRSpec G395H dispersion table `disp.fits`. The latter has SHA-256
`484de665c40deb91df1df9c4fb82bee191fa85db6f50564b6273d5eac6c81c5a`.
[stellar.py](stellar.py) records the PHOENIX URLs and digests. The shared
inputs in `work/w39/inputs` are read-only molecular line snapshots and CIA.
The [private opacity store](../STORAGE.md) is checked for exact equality
of each request. The new grid covers 500–1350 K.

## Execution order

Each job uses [trial.py](trial.py). The local receipts contain commands,
parent receipts, inputs, outputs, versions and timings. Use a new job ID
for each check. To reproduce the whole sequence, restore the private
inputs and use a separate work tree. Scientific results require the
matching data and software. A metadata check alone only validates pins.

1. `intake1` checks ancestry and the temporal split. `inputG1a`,
   `inputSa` and `inputMa` verify the 21 individual Stage 2b X1DINTS
   files. No multi-visit product is used. The reduction begins with
   extracted time series. Detector ramp fitting and pixel extraction
   remain those of the archived pipeline.
2. Apply `exposure.py`, `white.py` and `depth.py` separately. Use
   `whiteG12` for the quadratic baseline. The linear development fit
   is retained. `design1` pins the visits, transforms and nominal errors.
   `planned1` rebuilds the response at this support without G2 measurements.
3. Run `lines.py`, `response.py`, `fixtures.py` for G, S and M. Numeric
   suffixes on these jobs refer to grid settings. For example `linesG2`
   is a frequency refinement. It contains no observed spectrum. See
   `gridTest1`, `phys1`, `injectLight1`, `scoreTest1` and `refitTest2`.
4. `pack1` accelerates the proposal only. A low-support Sobol pilot and
   a first mixture set relative scales. Each production run uses
   Nautilus on a mixture with separate likelihoods. `replay.py`
   recomputes all reference draw likelihoods on the full frequency grid.
   `bands1` integrates the fitted detector calibration for posterior
   plots. Forecast bands instead use a new calibration and spot fraction.
5. Evaluate gas omissions under their own normalized priors. Compare
   the two proposal designs in both directions. Run `sensitivity.py`
   on the reference and supplemental designs and `diagnose.py` for the
   stellar priors. The [transfer note](../uses/forecast11.md) describes
   the separate synthetic comparison of predictive distributions.
6. `pairs1` generates 17,664 visit pairs. The independent `bank` jobs
   construct common quadrature points using noiseless models, then
   `simulate_bank.py` computes their full physical spectra. `power.py`
   re-estimates B, N, B+S and N+S on every pair and separates calibration
   from verification. Repeat the coverage integral with GL6 as a check.
7. `forecast.py` binds the posterior, numerical checks and scoring code.
   The release decision also binds each individual visit registration.
   `check_gate.py` uses synthetic trees. `check_release.py` scores a
   simulated vector and exercises missing and displaced pixels.

### Follow-up on integration precision

2026-12-31 UTC, after the gas fits and before combining any calibration
scores. Two issues arose in the exploratory training sensitivities.
Keep the original forecasts, gas estimates and thresholds fixed.

- `refBroad1` used probability sampling with known inclusion weights.
  The SOSS core test still had only 490 effective draws for N+S.
  Use all available integration points of the same two supplemental
  designs for the final control estimates, including all five omissions.
  Keep the partial calculation for comparison.
- Reweighting the reference integrations for the three stellar priors
  gave as few as 20 effective draws in the wide comparisons. Use two
  additional designs with base seeds 570301 and 730301. Mix the original
  six likelihoods and the same six likelihoods under each alternative
  normalized stellar prior for sampling only. Check the 24 components
  against the original integrals for each model and seed. Use all points
  on the reference grid. Apply the same paired precision checks to these
  results, and show missing values for unresolved tests. This diagnostic
  uses no simulated outcomes and gives no permission to access G2.

For example, this small check neither reads nor requests observations.
Choose an unused job name.

```sh
source hatp11b/env.sh
JAX_PLATFORMS=cpu python -B hatp11b/trial.py "check$(date +%s)" "Check contrast algebra" \
  -i hatp11b/contrast.py -o test.json -- hatp11b/check_contrast.py
```

### Trial history

Use `audit.py --commands` for the complete order and arguments. The
primary draws are `main1`, `main2`, `omit1` and `omit2a`. Retain the
failed synthetic fixtures `gateTest1` and `gateTest2`. The isolated
test harness was corrected and expanded through `gateTest4`. The
interrupted jobs `omit2` and `refPrior1` are excluded. The first three
completed gas archives in `omit2` match the repeated `omit2a` files
byte for byte. All 610,816 G spectra and calibration tangents in
`refPrior1` match the complete retry `refPrior2`. The first finished
S temperature block (168,973 draws) also agrees exactly.

`control1` and `control2` compare the original and supplemental designs.
`stellarStress1` and `stellarStress2` do the same for alternative stellar
priors. `testPower1` and `testQuad1` use banks 1–3. Only `precision1`
uses bank 4. The audit independently reconstructs the paired scores,
thresholds, hit counts and binomial bounds. Verify the private files
in place, since the trial store retains large arrays by digest.
For a new copy of the report, set `H11_JOB` to a fresh output directory
and run `JAX_PLATFORMS=cpu python -B hatp11b/report.py full` after the
registration checks. This procedure never invokes the observation loader.

For the report, use the [OFL Noto Sans JP variable font](https://github.com/google/fonts/tree/main/ofl/notosansjp)
with SHA-256 `c2f3b4d463500a2ddcd3849cded1fceeb9fd6d1c32e6cbecd568453ba50fc68f`.
The private cache includes the license and two TrueType instances, built
with fontTools 4.69.1. The report uses embedded subsets.

```sh
for weight in 400 700; do
  python -m fontTools.varLib.instancer work/hatp11b/cache/NotoSansJP.ttf \
    "wght=$weight" --update-name-table -o "work/hatp11b/cache/JP$weight.ttf"
done
```
