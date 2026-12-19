# RCE correspondence and archived R8 state

The shared definitions belong to Planetlib. This provider record concerns
ExoJAX's flux signs, interface indices, alternative stability conventions,
fixed-mask equations and conditional implicit derivatives. Radiation,
composition, opacity, boundary conditions and their scientific applicability
remain explicit caller choices.

`wasp18b_r8.json` is a portable extract of the final C482 state from the
2026-11-24 WASP-18b experiment. It preserves all temperatures, pressure nodes,
radiative flux offsets, stability excesses and the archived certificate mask.
Original report and helper hashes identify the extraction provenance. Those
private drivers, opacity datasets and complete execution reports are not
included; this extract cannot reproduce the original radiation or nonlinear
solve.

The offline test evaluates the shared fixed-mask equalities on the stored
diagnostics. Their largest native-tolerance-normalized residual is about
5.4474e6, so the candidate fails even a necessary equilibrium condition. The
run's evidence audit passed, but its equilibrium flag is false and its stop
reason is `no_decreasing_step`. The archived status is kept separate from
fresh synthetic CPU correspondence checks.

This failure says nothing about existence of other roots or the validity of
CKD comonotonicity. Three-grid convergence, complete opacity accuracy, physical
applicability and HMC readiness remain unresolved. The successful C482 memory
recovery is an execution result, not a scientific equilibrium certificate.

The corresponding native Claim and Assessment distinguish the rejected
archived candidate from broad unknown applicability and convergence claims.
The source manifests are selected-file pins, not an exhaustive transitive
dependency lock. New test runs do not renew the historical execution evidence.

`receipt.json`, `pytest.log` and `junit.xml` preserve the 2026-11-28 CPU
float64 execution: ten synthetic provider cases and one archived-state
rejection check passed. The receipt records source/fixture hashes, native
equation and model digests, the installed MCEG revision, dependency versions,
backend, precision and exact case identities. The finite provider Claim is
supported only for those ten cases. The archived candidate Claim is
contradicted because its equilibrium criterion failed; the passing rejection
test does not turn that failed candidate into a success.

With the optional inspection and provider dependencies installed:

```sh
PYTHONPATH=src JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 \
  python -m pytest -q tests/model_contracts/test_rce.py \
    tests/model_contracts/test_rce_r8_evidence.py
python -m pytest -q --confcutdir=tests/mceg_metadata tests/mceg_metadata
```

The final metadata suite passed 24 tests. The full optional provider suite
passed 31 tests with the one previously recorded odd-length convolution
expected failure. Numerical package source was unchanged. These checks
neither ran a new atmospheric GPU job nor resolved the C482 nonlinear stall.
