# Continuation experiments

These controls cover the earlier P8 experiments on initialization and branch
selection. The tests exercise trial steps, stopping rules, failure accounting,
restart behavior and directional derivatives using small inputs.

Run from `rce/wasp18b/` in the full example environment.

```sh
python -m pytest -q tests/unittests/examples tests/integration/offline/examples
```

The `diagnose_`, `check_` and `resume_` scripts depend on the original P7
inputs and GPU reports. They read existing data under `results/`. A full
rerun requires those files and an appropriate ExoGibbs checkout on
`PYTHONPATH`. Keep new outputs outside the curated records. The later
[CPU trajectory replay](../README.md#replay-two-transitions) needs only the
public measurements.
