# Radiative–convective equilibrium on WASP-18b

The [JWST eclipse fit](mceg/studies/wasp18b/profile/) uses 121 measured
eclipse depths and a 122-layer atmosphere. Lowering the C/O search floor
moves the best fit from 0.20 to 0.135, yet changes every predicted depth
by less than one eighth of its uncertainty. See the spectra and profile
likelihoods there, or check the values with the CPU test below.

## Why check multiple equilibria?

Two solutions of the same 482-layer test differ locally by up to 610 K.
Their spectra differ by only 0.00452 in the norm weighted by the supplied
errors. [The numerical report](documents/design/rce/p8_nuts_2026-12-15.rst)
explains why the study checks equilibrium, derivative accuracy and retrieval
performance separately.

![Two equilibria at the same forcing](documents/design/rce/p8_front_2026-12-15.png)

Run the commands below from `rce/wasp18b/` in a
[recursive checkout](../../README.md). They use Python 3.11 on Linux.

## Replay two transitions

```sh
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -B tools/replay_rce.py continued_turn
```

The driver checks 23 measured positions in two consecutive NUTS transitions
for a 122-layer atmosphere. Look for `exact_events: True` in the result.
`pending` gives the first point in the third transition that needs a fresh
physical calculation. Omitting `continued_turn` replays all nine cases.
The runner maps the provider checkout to the original source names before
checking hashes. It leaves the recorded sampler and gradients unchanged.

Use the same environment to verify the eclipse fit and its interval
endpoints from the stored spectra.

```sh
PYTHONPATH=src .venv/bin/python -m pytest -q tests/rce_study/test_profile.py
```

## Inspect the scientific limits

The [MCEG guide](mceg/) shows how to inspect the evidence without installing
the numerical dependencies. [The study record](mceg/studies/wasp18b/)
tracks 17 models and 54 uses. Short numerical trials reproduce the recorded
transitions. Error calibration, resolution, physical support for the branches
and recovery of C/O with noise remain open before scientific interpretation.

## Where to work

| Location | Purpose |
| --- | --- |
| [examples](examples/) | Atmospheric inputs, opacity preparation and the [P7 workflow](examples/rce_wasp18b_p7.rst) |
| [continuation](continuation/) | Branch selection, thermal seeds, mask changes and recovery checks |
| [tools/rce](tools/rce/) | Numerical controls, likelihoods and trajectories |
| [tests/rce_study](tests/rce_study/) | Numerical checks using compact inputs |
| [tests/integration/offline](tests/integration/offline/) and [tests/unittests](tests/unittests/) | Tests for the atmospheric examples |
| [results](results/README.rst) | Curated records and dated sources kept at the paths used in the evidence |
| [mceg](mceg/) | Model inventory, adoption decisions, checks and open questions |

Use `PYTHONPATH=src .venv/bin/python -m pytest -q tests/rce_study tests/model_contracts`
for the compact suite. The offline example suite needs the full provider
dependencies. In a separate environment install `./vendor/exojax` and
`pytest`, then run `python -m pytest -q tests/unittests tests/integration/offline`.

The ExoJAX submodule fixes the provider version used for the transfer.
Relative links expose the original `src/`, common helpers and test fixtures
without maintaining a fork. Full physical solves and `--archive` require the
original private tables, raw outputs and additional historical drivers.
Use the [archive check](mceg/README.md#check-a-separate-private-archive)
to verify the original working files in place.
Use `outputs/` for new local runs.
