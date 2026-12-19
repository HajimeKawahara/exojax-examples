# WASP-18b RCE review

The [December 15 numerical report](../../../documents/design/rce/p8_nuts_2026-12-15.rst)
summarizes the physical controls, sampling experiments and limitations.

Use the [optional inspection environment](../../README.md). Run from
`rce/wasp18b/`. These commands read the records without importing ExoJAX,
JAX or NumPyro.

## What a clean checkout can reproduce

[The study tools](../../../tools/rce) and the compact measurements here
support offline CPU replay. Run the [replay command](#replaying-the-measured-requests-on-a-cpu)
to check the recorded trajectories or select just `continued_turn`.
The [December 19 comparison](refactor.json) records the separate checks
of the shared single- and two-branch implementation.

The dated sources in `results/` preserve the exact implementations selected
by the model records. Full atmospheric calculations and `--archive` need
the original research checkout, private tables, raw measurements and
additional historical drivers. Absolute paths in the measurements identify
the original inputs. They are not needed for the portable checks.

## Reading a readiness result

Use `--summary` to see the outcome, model revision and SHA-256 digest for
each use. Combine `--require` options to check a group. The exit code
requires every named use to pass in its own scope. For example, the
following checks cover the corrected 122-layer numerical trial.

```sh
review=tools/review_rce_study.py
python "$review" --summary --require wasp18b.candidate_scores \
    --require wasp18b.candidate_path --require wasp18b.candidate_replay
python "$review" --summary --require wasp18b.candidate_scores \
    --require wasp18b.turning_path --require wasp18b.turn_replay
python "$review" --summary --require wasp18b.continued_turn \
    --require wasp18b.resume_candidate
python "$review" --summary --require wasp18b.preparation
python "$review" --plan wasp18b.preparation
```

The first group checks the score, the depth-limited transition and
its exact replay. The second group checks the deeper [physical
trajectory](turning_path.json) and its [replay](requests_turning_path.json).
The deeper tree turned after seven steps and changed position.
Two discarded proposals exceed the spectral error budget if a single
fixed derivative replaces the full response. Follow `retain_physical_turn`
and inspect [both comparisons](turn_response.json).

The third group checks [two consecutive turns](continued_turn.json)
at step 0.48 and the [first missing request](next_request.json) in
the third transition. All 23 positions have a [CPU replay](requests_continued_turn.json).
Even after updating the derivative at the first selection, six discarded
positions exceed the spectral error budget in the [second tree](second_response.json).
Follow `keep_nonlinear_continuation` under `--model wasp18b.retrieval`.
The pilot uses a fresh physical calculation at each new point.
These short trials cannot establish mixing.

The preparation check exits with code 1 while the target has unmet
scientific requirements. The plan lists the checks that remain open.
Look up each entry in `next_investigations` using `--plan`. The
`waiting_on` list explains the dependencies of a deferred check.
For example, a recovery on a single column can test a numerical method
while the choice among equilibria remains open.

The 32-layer P7 run uses a separate group of checks. The initial
comparison uses six draws per stream under each of two proposal
settings. The fixed proposal now has ten draws per stream. The
[matched comparison](conditional_start.json) and [fixed proposal
diagnostics](fixed_6.json) support continued numerical trials. There
are too few draws for posterior estimates.

```sh
python "$review" --summary --require wasp18b.conditional_start \
    --require wasp18b.recovery --require wasp18b.replay_extensions
```

For the eight-draw extension, use the following group to include the
rounding case and the step comparison. The [boundary test](boundary_scores.json)
uses an independent one-sided difference at a physical C/O of 0.2.
The [matched comparison](step_pair.json) checks energy changes on
the seventh transition of each stream. The second stream motivated
this comparison, so it can overstate the improvement on other paths.

```sh
python "$review" --summary --require wasp18b.fixed_eight \
    --require wasp18b.offsets --require wasp18b.boundary_scores \
    --require wasp18b.half_step --require wasp18b.step_pair \
    --require wasp18b.fresh_steps --require wasp18b.third_step \
    --require wasp18b.fixed_ten --require wasp18b.tenth_step
```

The [ten-draw check](fixed_10.json) extends the eight-draw parent
after the rounding issue. Its [replay](requests_fixed_10.json)
includes all 167 parent positions, 52 additional measurements and
30 transitions. At draw ten, stream two again had a large maximum
energy error, 21.79. No new C/O position rounded to the lower bound.

At step 0.24 the [same tenth transitions](tenth_step.json) used
53 steps in place of 31. Stream two's peak fell to 0.09588.
The paths reach different endpoints. The smaller step reduced
absolute energy errors at 23 of 25 shared signed times. Follow
`conservative_steps` in the conditional model for all nine pairs.

On the research host, use the review command below to keep the
complete inputs separate from the exported settings. It checks
all parent logs and replays both steps.

```sh
export PYTHONPATH=tools/rce:results:examples:src:../exogibbs/src
JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    taskset -c 124-127 python -B results/review_rce_p7_tenth_step_2026_12_18.py \
    results/rce_p7_tenth_step_2026_12_18_3.jsonl
```

The [third step size](third_step.json) reuses the starts of the
seventh transitions. At step 0.16 the largest energy error of each
stream decreased again. This took 93 steps across three streams.
The earlier settings took 37 each.

The new [full](fresh_48.json) and [half](fresh_24.json) steps use
three additional random keys at the original starts. The comparison
meets the numerical checks. The separate `equal_cost_repeat` assessment
is contradicted. The smaller step required 53 steps instead of 29
and increased one of the three peak errors.

To see why a fit can move away from its injection, follow
`--model wasp18b.local_recovery` to `measured_contrast` and
`keep_measured_fit`. The [five measurements](fit_geometry.json)
include the change in chi square relative to the true spectrum,
its decomposition into signal and noise terms, and the value
predicted by a linear response at the injection. The
`wasp18b.fit_geometry` use checks this particular comparison.

### Rechecking the two noisy endpoints

The two starts used the same noise draw. The [complete fit histories](local_recovery.json)
pass the numerical stopping tests. Both recover C/O in the noiseless case.
With noise both miss the three standard deviation target on C/O.
Use the first command for the numerical checks. The second exits with
code 1 because `corrected_injection` is contradicted. The open check
`test_nonlocal_recovery` keeps this result visible in the plan.

```sh
python "$review" --summary --require wasp18b.local_fit \
    --require wasp18b.fit_replay --require wasp18b.recovery_loss
python "$review" --require wasp18b.local_recovery --summary
python "$review" --plan wasp18b.local_recovery
```

Run the following command from the checkout or the extracted review
archive using NumPy and PyYAML. It reads the saved [synthetic predictions
and derivatives](fit_replay.json). A QR calculation checks the 27 distinct
measurements and the correction history in physical coordinates. Expect
`'recovery': [True, False]` for the noiseless and noisy experiments.

```sh
python -B results/replay_rce_p8_local_fits_2026_12_17.py
```

The [comparison at the injected C/O](recovery_loss.json) uses the same
data. The two [paths](../../../documents/design/rce/p8_recovery_2026-12-17.png)
end near 0.494. At the known input of 0.224 the nonlinear increase in
chi square is at most 3.29. Using either endpoint derivative over that
whole interval predicts an increase above 16.

Check `--require wasp18b.carbon_response` to inspect the
[local derivative test](carbon_response.json). Its two small
perturbations in each direction reproduce the slope to better
than one part in ten million. Follow `separate_recovery_tests`
under `--model wasp18b.local_recovery` for the reason to retain
both the verified slope and the failed precision check.

### Testing the two fitted spectra on fresh noise

In [the fixed pairs](carbon_contrast.json) the injection and each
noisy endpoint differ by about 0.270 in C/O. Under the supplied
independent errors the two spectra can be confused about 12 percent
of the time at equal odds. With residuals from fully eclipsed blocks,
the alternative wins in 21 to 24 percent of the refits at the injection.
See `interpret_carbon_error` for the comparison with the fixed covariance.

```sh
python "$review" --summary --require wasp18b.carbon_contrast
OPENBLAS_NUM_THREADS=1 python -B results/check_rce_p8_carbon_contrast_2026_12_19.py
```

The second command uses NumPy and PyYAML to repeat the Gaussian
comparisons with both spectra fixed. Recomputing the eclipse counts
requires the original visit archive. These counts concern one visit.
The extra Gaussian trials provide no additional fitted endpoints.

### Spectra and gradients at a cold input

The [pressure comparison](response.json) includes A and B on the
same 354 and 418 layers, the two finer references and the interrupted
B correction. The second B calculation reproduced all three saved
iterations. It recomputed the whole column. Use the two checks together
to see how a change in pressure resolution differs from a choice
between the two cold solutions.

```sh
python "$review" --summary --require wasp18b.cold_response \
    --require wasp18b.grid_contrast
```

The estimated probability of choosing the other spectrum is about
49.9 percent on [354 layers](distinguish_354.json) and
[418 layers](distinguish_418.json). The [482-layer
comparison](distinguish_482.json) uses the displaced solution at
node 170. None of the three comparisons establishes physical odds.

### Inspecting a change to the equilibrium calculation

For a worked example, follow `--model wasp18b.grid_column` to
`paired_stop`. The first prior block stopped at a temperature for
which computing the residual with and without derivatives gave
different stopping decisions. The decision `compare_residuals` records
the original evidence, rejected alternatives and the test for
reconsidering the change. The resolution of `recheck_paired` cites
the interruption and the [45-point repeat](common_prior.json).
Check `--require wasp18b.grid_prior` to verify the discrete controls.
The comparison includes the unstable prior equilibrium at anchor 4.

The following group also checks the common initial temperature rule
on the interior probes, six synthetic fits and two measured transitions
for each of the three streams. The continuation consumes every original
measurement and includes seventeen new positions. Its selected indices
match the first two draws in the fixed pilot extension.

```sh
python "$review" --summary --require wasp18b.grid_probes \
    --require wasp18b.grid_prior --require wasp18b.grid_recovery \
    --require wasp18b.grid --require wasp18b.grid_continuation
```

## Inspecting the complete records

```sh
python tools/review_rce_study.py
python tools/review_rce_study.py --plan wasp18b.preparation
python tools/review_rce_study.py --model wasp18b.thermal
python tools/review_rce_study.py --model wasp18b.conditional
python tools/review_rce_study.py --require wasp18b.fixed
python tools/review_rce_study.py --require wasp18b.replay
python tools/review_rce_study.py --require wasp18b.transition
python tools/review_rce_study.py --model wasp18b.retrieval
python tools/review_rce_study.py --model wasp18b.linear
python tools/review_rce_study.py --model wasp18b.corrected
python tools/review_rce_study.py --model wasp18b.linear_p8
python tools/review_rce_study.py --require wasp18b.p8_linear
python -m mceg model mceg/studies/wasp18b/contract.yaml --model wasp18b.thermal --format mermaid
python -m mceg explain mceg/studies/wasp18b/contract.yaml --decision diagnostic_target --investigation
python -m mceg coverage . --inventory mceg/studies/wasp18b/models.yaml --tracking mceg/studies/wasp18b/tracking.yaml --stage exploration
python -m mceg graph --provider exojax --root . mceg/contracts/radiative_convective_equilibrium.yaml mceg/studies/wasp18b/contract.yaml mceg/studies/wasp18b/inference.yaml > graph.json
```

The report separates recorded model revisions, file integrity and support
for each use. Supply [`--archive ROOT`](../../README.md#check-a-separate-private-archive)
to verify local evidence stored separately. Each map covers the named
reports, arrays or programs.
The [location map](artifact-locations.yaml) resolves historical source
files by path and SHA-256 for this archive check only. Current code is
checked against the study inventory and the files selected by each subject.
The physical drivers also verify the large external opacity inputs. The
maps omit those external files.

Use `--model` for a trace from one mathematical revision to its adoption,
assessments, implementation revision, entry points and evidence files.
The same view lists the uses, decisions and open or resolved checks that
reference those assessments in the same contract. For instance, the
conditional model records why the third initialization step crossed the
C/O bound and how the experiment chose a shorter step. The original failed
proposal remains visible after a successful repeat.
The SHA-256 on each trace identifies the mathematical model. The subject
in the named contract pins the corresponding source files. A model can
have a supported assessment and a contradicted one under different tests.
For example, `wasp18b.thermal` retains both the original finite differences
and the narrower measurements that stay on one side of a slope change.
Each model trace includes the source hashes grouped by subject and the
settings for every measured context. Match a record's digest to the
assessment in a decision or use manifest to check which result informed it.
The full report also covers investigations without a mathematical model pin.

The conditional and linear models share the original box and observations.
Their residual uses the measured depth `datum`. The synthetic recovery
and trajectory tests retain the injected depth `y`. Check the context for
the source of the data used by each assessment.
The former evaluates a fresh equilibrium at each new point. The latter
freezes one spectral Jacobian to check the sampler against independent
integration. The decision `compare_metrics` records why a depth cap can
be useful for a short test and still fail the longer sampling checks.
The `wasp18b.fixed` use checks one unadapted P7 tree per starting point.
The `keep_full_response` decision links both models to the measured errors
of the linear approximation along the adaptive and fixed physical paths.
The first three full turns justify continuing that experiment. The
preparation requirements for the corrected P8 fit remain separate.
The `wasp18b.transition` use covers one short NUTS tree per corrected
atmosphere with separate synthetic injections. Follow its model trace
to find the pressure stops and the two specific clipping warnings. Each
warning requires an independent detector calculation at the same position.
The decision `repeat_physical_tree` explains which measurements enter
the two integrations and why the observed target remains separate.

For a complete example of a numerical correction, follow
`wasp18b.corrected` from the `cycle_122` assessment through the
`transfer_temperature` decision. The failed steps are in
[transfer.json](transfer.json). The subsequent `transfer_candidate`
resolution cites the stop and the verified profiles in
[candidate_grids.json](candidate_grids.json). The assessments
`profile_refinement` and `projection_changes` measure the effect on
temperatures, sensitivities and bounded linear fits. The
`wasp18b.p8_linear` use checks settings on that fixed tangent.
The decision `separate_proposal_checks` explains the depth choices.

Use `--plan wasp18b.preparation` for checks on the corrected P8 target.
Its `models` section identifies each required claim by model revision,
digest and tracking status. Follow `--model wasp18b.retrieval` for the
proposed target, including claims still awaiting measurements. Each open
action links to its assessment and completion criterion. The same report
includes related decisions with their evidence, scope and conditions
for reconsideration. Each investigation can name prerequisites in
`requires` and earlier measurements in `sources`. Here the prerequisites
are assessment IDs in the same contract. The report gives their
recorded status. A source path can match assessments from either
contract. Each match includes the file hash, the specific claim and
any model pins. A missing reference is an inspection error. These
links help plan the next calculation and leave the use criteria unchanged.
Start with `next_investigations` for the open checks whose prerequisites
are supported. Look up each name in `investigations` for its evidence and
completion criterion. The `waiting_on` map lists the assessments still
needed for each dependent check. If the inspection finds an integrity
issue, it offers no next investigation until the issue is resolved.
An investigation describes work to review. It cannot authorize a run.
For example, `map_support` links the stalled A trials to the separate
solution with the sharp temperature drop at node 170. The assessment
of the earlier stagnation has no mathematical model pin.

In a decision's `basis`, use each assessment's
`models`, `subject` and `context` to trace the model actually tested.
For example, `compare_starts` distinguishes the P7 recovery test
from the pending recovery on the corrected P8 model. A successful diagnostic can
inform a decision while the broader requirement stays open.
Use `--require wasp18b.preparation` to gate that use by exit code.
The separate `wasp18b.observations` use also requires evidence from the
actual chains before interpreting them. Neither use selects a branch by
the number of successful solves.

Repeat `--require` in the same command to check several uses together.
Each keeps its own subject, context, evidence and implementation pins.
For example, the following check includes the original recovery and
the separate interior probes with the new temperature initialization.

```sh
python tools/review_rce_study.py \
  --require wasp18b.recovery --require wasp18b.grid_probes
```

If one use is withheld the command returns a failing exit code even
when the last use passes. A successful exploratory check applies to
the specified numerical experiment.

Use `--require wasp18b.full_prior` to check the historical December evidence
for retrieval. A withheld use exits with code 1. Detected integrity issues
exit with code 2. A clean audit alone cannot authorize an observational fit.
An exploratory use has the separate outcome `exploration_permitted`.
Use the exact name in the report when checking one of these narrow uses.

For each use, `requirements` lists the entry point, the required assessments
and the ones still blocking that use. Match its `follow_ups` to
`investigations` in the same contract to find the action and completion
criterion. The `pending` list covers unfinished model records. Fix file
integrity issues first. A changed file can invalidate a use even when
the corresponding scientific question has already been answered.

Open `graph.json` in the MCEG Viewer. The graph includes the equilibrium
equations and both application contracts. Follow a mathematical model to its
claims and assessments, then open the evidence and its input map. The Viewer
reads a snapshot. Rebuild it after editing the records.

## Replaying the measured requests on a CPU

Check `wasp18b.replay` above. Use a separate numerical environment with
JAX and jaxlib 0.6.2, NumPyro 0.19.0, NumPy 1.26.0, SciPy 1.14.1 and
PyYAML 6.0.2. From `rce/wasp18b/` run

```sh
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B tools/replay_rce.py
```

Supply a case name such as `continued_turn` to run only that check.
The [December 19 replay](refactor.json) compares every event and requested
position with the original measurements. The nine cases cover 642 visits
and 109 transitions counting repeated prefixes. The separate two-branch
check used seven pairs from the local archive. The log likelihood and
all three physical derivatives matched byte for byte at all 649 visits.

Single-branch requests can reach rounded endpoints. The paired calculation
requires both solutions inside the open box. Keep the original order of
operations in each Jacobian contraction to preserve the exact trajectory.

The two P7 pilots should report 30 positions and nine transitions, then
20 positions and three transitions. The first extension rechecks the
prefix and reports 66 positions and 21 transitions including that
prefix. The fixed extension reports 105 positions and 18 transitions.
Every replay compares the internal coordinates to an independent
integration, including any proposal reported at the lower C/O limit.
See the rounding example in
[rounded_proposal.json](rounded_proposal.json). The eight-draw replay
covers 167 measured positions and 24 transitions. Ten positions in the
second stream reached a rounded C/O value of 0.2. The original inverse
failure stays in [fixed_8.json](fixed_8.json). Use
`--require wasp18b.fixed_eight` for both the physical and offset checks.
The [curvature comparison](step_curvature.json) distinguishes the
verified first derivative from a failed second derivative precision
test. The latter probe is a diagnostic of the integration step.
The ten-draw replay must also preserve the exact prefix. Its ten
rounded proposals all come from the eight-draw parent.
The two single-transition 122-layer runs report four and eight positions.
The continuation reuses the eight, adds 15 and verifies both transitions.
Each sampler replay requires `exact_events` to be true. The `continued_turn`
case reports `pending` at the first new request for a third draw. The check
also verifies that a nearby cached response cannot satisfy the request.
These totals include any warmup and discarded proposals. The stored
residuals and derivatives suffice to repeat the sampler at exactly these
positions. Any new position stops the replay. Only the original physical
driver can extend a chain. If the replay differs, check the file hashes,
numerical versions and CPU settings before investigating the first change.

## Numerical checks from the full research checkout

Use a separate numerical environment for these commands. The measurements
use JAX and jaxlib 0.6.2, NumPyro 0.19.0, NumPy 1.26.0, SciPy 1.14.1 and
64-bit arithmetic. Keep the ExoGibbs checkout matching the recorded source
digest next to ExoJAX. Set the variables below from the ExoJAX root.

```sh
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH=tools/rce:examples:src:../exogibbs/src
```

For a small end-to-end check of the synthetic P6 solver and sampler, use
a new output file. This example has too few draws to assess mixing.

```sh
python tools/rce/synthetic_nuts.py --chain 0 --warmup 20 --draws 4 --output example_synthetic.jsonl
```

Check the final `complete` event. Its evaluation count must agree with the
`ACCEPTED` count. This is a numerical status for all evaluations, including
warmup and discarded proposals. Divergences are recorded separately.

### Historical physical drivers

The dated P7 and P8 commands below require the original source files at
the recorded paths. Use the December 15 checkout for those commands.
The December 15 inspection ZIP also supports its original compact replay
commands. It omits the private physical archive. Keep the historical
input hashes intact when testing a newer implementation.

For the physical P7 candidate the following commands inspect the three
planned starts and the saved responses. They need the original assets
and local archives. They do not launch another physical calculation.

```sh
export PYTHONPATH=tools/rce:results:examples:src:../exogibbs/src
driver=results/check_rce_p7_current_2026_12_15.py
pilot=results/rce_p7_conditional_2026_12_15.jsonl
python "$driver" plan "$pilot"
python "$driver" review "$pilot"
```

Parallel reductions can differ in the last few bits. Preserve the backend,
CPU affinity and versions when resuming a physical calculation. A missing
measurement suspends the trajectory. Any inconsistent checkpoint, failed
equilibrium or invalid derivative requires investigation.

The full review of a finished run also takes `--output` with a fresh
JSON path and replays the random selections. See the report for the
continuation procedure. Every scientific use has a separate MCEG check.

To continue the fixed trial, use a completed local parent and new paths
for every output. The following example adds two draws per stream.
`prepare` rechecks the entire parent. `resume` can take several hours.
If the time budget expires at a checkpoint, run `check` on that segment
and supply it as the next input to `resume`. Keep the parent and total
draw count fixed until all streams finish.

```sh
driver=results/continue_rce_p7_offset_2026_12_16.py
parent=results/rce_p7_fixed_six_2026_12_15_1.jsonl
taskset -c 124-127 python "$driver" prepare "$parent" results/extra_start.jsonl --draws 8
timeout --signal=INT --kill-after=45s 28300s taskset -c 96-107,114-117 \
    python "$driver" resume "$parent" results/extra_start.jsonl --draws 8 \
        --seconds 21500 --output results/extra_segment.jsonl
taskset -c 124-127 python "$driver" check "$parent" results/extra_segment.jsonl --draws 8
```

After the last segment use `review` with the same parent, the completed
segment, `--draws 8` and a fresh `--output` path. The offset driver
rechecks the six-draw parent with its original audit. For later draws
it preserves the internal logit during replay. Inferring it from a
rounded C/O value can otherwise give an infinite weight error. Keep
the physical coordinates and prior bounds unchanged. The ten-draw
extension uses `results/rce_p7_fixed_eight_2026_12_15_2.jsonl`
as its parent. Repeat the sequence with fresh output paths
and `--draws 10` to check that restart.

The local parent, private opacity tables and raw measurements are
required for new calculations. The compact inspection archive supports
the exact replays above.

The `wasp18b.conditional` use refers to the three short numerical
trajectories with measured depths. Check it separately from the
`wasp18b.preparation` use for a full corrected retrieval. The former
records every physical request and the random choices inside each
tree. It can pass with limited tree depth or inadequate mixing.

To repeat the short physical trial on the same research host, use
fresh paths for both outputs. The first command runs the equilibrium
and spectral calculations. The second independently replays the trees.
The time limit applies to one physical job. The audit requires all
three chains and all their records.

```sh
driver=results/check_rce_p7_current_2026_12_15.py
trial=results/local_p7_trial.jsonl
timeout --signal=INT --kill-after=45s 28300s taskset -c 72-87 python "$driver" run "$trial"
taskset -c 108-111 python "$driver" review "$trial" --output results/local_p7_review.json
```

For the depth-eight check, the fixed driver reuses the measured starts
and takes the step and covariance from the independent linear control.
These two commands replay the saved calculation without solving a new
atmosphere. The review checks the stopping condition of each tree and
the weighted draws against the stored physical responses.

```sh
fixed=results/check_rce_p7_fixed_2026_12_15.py
pilot=results/rce_p7_fixed_2026_12_15.jsonl
taskset -c 108-111 python "$fixed" plan "$pilot"
taskset -c 108-111 python "$fixed" review "$pilot"
```

To repeat the physical test, use a fresh path in place of the saved
pilot. The driver can stop after a complete batch. For an incomplete
file, use `resume` with that file and a fresh output path. Each segment
retains its parent digest. A numerical failure stays in the record and
cannot be resumed as a voluntary pause.

```sh
trial=results/local_p7_fixed.jsonl
timeout --signal=INT --kill-after=45s 28300s taskset -c 96-107,114-117 python "$fixed" run "$trial" --seconds 20500
taskset -c 108-111 python "$fixed" check "$trial"
```

For the two short synthetic P8 trajectories, the following audit checks
the actual physical requests, derivative tests and random choices. It
uses the full research checkout and writes a new report. The audit can
take several minutes on the CPU. It needs the archived input files and
excludes the interrupted partial sum.

```sh
audit=results/resume_rce_p8_third_2026_12_15.py
taskset -c 108-111 python "$audit" --steps 3 --output results/local_transition.json
```

To recheck the corrected candidate in the full checkout, use the
saved 32-, 62- and 122-layer measurements. Each command reads all
matching physical and spectral controls. It leaves the recorded
summaries unchanged. The response test includes the original
shorter runs and the new 122-layer initialization.

```sh
grid=results/restart_rce_p8_pressure_2026_12_15.py
for mode in review profiles fits
do
    python "$grid" --mode "$mode" --layers 32 62 122 --extended 32 62 122
done
```

For the two consecutive 122-layer transitions, the following commands
check the original measurements and locate the next request without
launching a physical calculation. The fourth new request had a recorded
stop before launch. The option `--repeat 3` checks that stop and its
retry at the same parameters. Compare the output with the compact
replay above. The third transition still needs new measurements.
On the original Linux host, run this read-only check from the current
checkout with Bash and Bubblewrap. The old sources are visible only
inside the two commands.

```bash
export PYTHONPATH=tools/rce:results:examples:src:../exogibbs/src
snapshot="$PWD/results/rce_p8_sources_2026_12_15"
original=(bwrap --ro-bind / / --dev /dev --proc /proc --die-with-parent --unshare-net)
for source in tools/rce/{physical_nuts,paired_nuts,implicit_controls,guarded_controls}.py tests/rce_study/test_guarded_controls.py
do
    original+=(--ro-bind "$snapshot/${source##*/}.txt" "$PWD/$source")
done
driver=results/retry_rce_p8_prestart_2026_12_18.py
"${original[@]}" taskset -c 108-111 python -B "$driver" review --count 15 --repeat 3
"${original[@]}" taskset -c 108-111 python -B "$driver" plan --count 15 --repeat 3 --draws 3
```

## Continuing an investigation

1. Check `issues` before interpreting any use. If a source or output differs,
   inspect the difference before choosing which model to run.
2. Follow an open assessment to its action and completion criterion. Keep the
   same inputs and tolerances for a repeat. Name a changed model or scope
   explicitly. Preserve unsuccessful measurements.
3. Check the returned equilibrium and its derivative separately. Include
   warmup and rejected proposals in numerical failure counts. Do not use
   solver success as a branch weight.
4. Pair the new output with a CPU audit and record a new evidence entry.
   A follow-up resolution needs evidence for its full scope. Keep the old
   assessment and create a new one when the conclusion changes.
5. Verify symbolic connections and numerical evidence before selecting the
   assessment in an adoption or use manifest. Repeat the review with the
   archive and run `python -m pytest -q --confcutdir=tests/mceg_metadata tests/mceg_metadata`.

The [physical contract](contract.yaml) records the two stationary profiles,
pressure tests and energy dynamics. The [inference contract](inference.yaml)
distinguishes the one-layer control, the synthetic P6 injection and physical
P8 trajectory requests. The inventory covers application code in
`tools/rce`. The library contracts retain the underlying equilibrium
equations. The study does not modify their historical decisions.

## Provenance

The December 15 review uses MCEG revision
`4b37f4fe76a741f7bc7d41a2c7c390b1ca431210`. Codex performed the local
review in the session described by the operator as “6.3 persistent”.
This label identifies the requested session configuration. Scientific model
identity comes from the model revision, selected source hashes, parameter
context and archived inputs. Review statements carry no human endorsement.

The [opacity comparison](opacity.json) links the parent and corrected
fingerprints to separate measured responses. It also lists candidate bands
from a fixed-temperature calculation. Treat those rankings as guidance for
new measurements. Use each reconverged atmosphere with its own spectral
derivatives.
