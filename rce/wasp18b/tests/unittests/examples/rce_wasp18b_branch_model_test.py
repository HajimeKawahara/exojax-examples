"""Check branch identity and failure isolation with a native two-root column."""

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from exojax.atm.rce_device import ColumnEvaluation


@pytest.fixture
def branches(monkeypatch, isolated_test_environment):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "results"))
    monkeypatch.syspath_prepend(str(root / "continuation"))
    monkeypatch.syspath_prepend(str(root / "examples"))
    model = importlib.import_module("_rce_wasp18b_p8_branch_model")
    continuation = importlib.import_module("_rce_wasp18b_deferred_mask")
    serializable = importlib.import_module("rce_wasp18b_validation").serializable

    def evaluate(t, tb, p):
        a, b = 2000.+20*p[0], 3500.+20*p[0]
        return ColumnEvaluation(jnp.array([100.+(t[0]-a)*(t[0]-b)/1000.,
                                           100.+tb-2500.-10*p[1]]),
                                jnp.array([-.1]), jnp.array(True), jnp.int32(0))

    def valid(t, tb, p):
        nodes = jnp.r_[t, tb]
        return jnp.all((nodes >= 1500.) & (nodes <= 4500.))

    column = SimpleNamespace(nodes=jnp.array([1., 10.]), internal_flux=100., evaluate=evaluate,
        temperature_valid=valid, entropy=lambda *args: 0., optical_depth=lambda *args: 0.,
        fluxes=lambda *args: 0., solver_options=dict(flux_atol=1e-5, flux_rtol=0., stability_atol=1e-8),
        solver_arguments=([1.], [.1, 10.], [2000.], 2500., 100., evaluate))
    solver = continuation.DeferredMaskContinuation(column, jnp.zeros(3), max_stages=2)
    source = dict(status="complete", passed=True, parameters=[0., 0., 0.], runs=[])
    for label, temperature in (("A", 2000.), ("B", 3500.)):
        solver.initial_state = (jnp.array([temperature]), jnp.array(2500.), jnp.array([False]))
        state = solver.run(jnp.zeros(3)).state
        assert state.converged
        source["runs"].append(dict(branch=label, strict_root=True, branch_retained=True,
                                   state=serializable(state._asdict())))
    original = dict(configuration=dict(prior_lower=[-1.]*3, prior_upper=[1.]*3), domains={})
    context = SimpleNamespace(bind=lambda f, column: jax.jit(f))
    models = [model.PreparedBranchModel(column, context, original, source, branch, solver=solver)
              for branch in ("A", "B")]

    def independent_audit(state, p):
        net = evaluate(state.temperature, state.bottom_temperature, p).net_flux
        return dict(finite_valid_returned_state=bool(np.all(np.isfinite(net))),
                    broadband_flux=dict(net=np.asarray(net)))

    for instance in models:
        instance.audit = independent_audit
    return models, source, original, context


def test_native_branches_remain_distinct_and_ignore_other_calls(branches):
    (a, b), _, _, _ = branches
    target = np.array([.1, -.2, .3])
    records = []
    original_seed = a.solver.initial_state
    for model, p, segments in ((a, target, 2), (b, target, 2), (a, -target, 2),
                                (a, target, 2), (a, target, 1)):
        row = {}
        state = model.solve(p, row, lambda: None, segments=segments)
        expected = (2000. if model.branch == "A" else 3500.)+20*p[0]
        np.testing.assert_allclose(state.temperature, [expected], rtol=0, atol=1e-5)
        np.testing.assert_allclose(state.bottom_temperature, 2500.+10*p[1], rtol=0, atol=1e-5)
        assert row["target_reached"] and all(r["strict_root"] for r in row["path"])
        assert a.solver.initial_state is original_seed
        records.append(row)
    assert records[0]["state"] == records[3]["state"]
    # The inherited response uses the same implicit equation on either branch.
    for model in (a, b):
        matrix = np.asarray(model.jacobian(jnp.r_[jnp.log(model.anchor_nodes), jnp.zeros(3)],
                                           model.anchor.convective_mask))
        dt = model.anchor_nodes[:, None]*np.linalg.solve(matrix[:, :2], -matrix[:, 2:])
        np.testing.assert_allclose(dt, [[20., 0., 0.], [0., 10., 0.]], atol=1e-10)


def test_converged_other_branch_is_rejected_and_never_cached(branches, monkeypatch):
    (a, b), _, _, _ = branches
    native = a.solver.run
    original_seed = a.solver.initial_state
    monkeypatch.setattr(a.solver, "run", lambda *args, **kwargs:
                        SimpleNamespace(state=b.anchor, stop_reason="converged"))
    record = {}
    with pytest.raises(FloatingPointError, match="physical branch support is undetermined"):
        a.solve(np.zeros(3), record, lambda: None)
    assert record["path"][0]["strict_root"]
    assert not record["path"][0]["anchor_guard_passed"]
    assert not record["target_reached"] and "state" not in record
    assert a.solver.initial_state is original_seed
    monkeypatch.setattr(a.solver, "run", native)
    recovered = a.solve(np.zeros(3), {}, lambda: None)
    np.testing.assert_allclose(recovered.temperature, [2000.], atol=1e-8)


def test_failed_audit_stops_before_transport_and_restores_seed(branches):
    (a, _), _, _, _ = branches
    original_seed = a.solver.initial_state
    a.audit = lambda *args: dict(finite_valid_returned_state=True, broadband_flux=dict(net=[101., 101.]))
    record = {}
    with pytest.raises(FloatingPointError, match="native_or_audit_failure"):
        a.solve([.1, .2, .3], record, lambda: None)
    assert len(record["path"]) == 1 and record["path"][0]["state"]["converged"]
    assert not record["path"][0]["strict_root"] and not record["target_reached"]
    assert a.solver.initial_state is original_seed
    json.dumps(record, allow_nan=False)


def test_callback_interruption_leaves_the_shared_solver_unchanged(branches):
    (a, _), _, _, _ = branches
    original_seed = a.solver.initial_state

    def interrupt():
        raise TimeoutError("Checkpoint")

    with pytest.raises(TimeoutError, match="Checkpoint"):
        a.solve([.1, .2, .3], {}, interrupt)
    assert a.solver.initial_state is original_seed


def test_a_tracking_guard_failure_is_resolved_by_explicit_path_refinement(branches):
    (a, _), _, _, _ = branches
    a.step_radius_K = 1.5
    coarse = {}
    with pytest.raises(FloatingPointError, match="local_tracking_guard"):
        a.solve([.1, 0., 0.], coarse, lambda: None, segments=1)
    assert coarse["path"][0]["strict_root"] and not coarse["target_reached"]
    fine = {}
    state = a.solve([.1, 0., 0.], fine, lambda: None, segments=2)
    assert fine["target_reached"] and len(fine["path"]) == 2
    np.testing.assert_allclose(state.temperature, [2002.], atol=1e-5)


def test_nonfinite_failed_return_remains_serializable(branches, monkeypatch):
    (a, _), _, _, _ = branches
    invalid = a.anchor._replace(temperature=jnp.array([jnp.nan]), converged=jnp.array(False),
                                status=jnp.int32(2))
    monkeypatch.setattr(a.solver, "run", lambda *args, **kwargs:
                        SimpleNamespace(state=invalid, stop_reason="invalid_state"))
    record = {}
    with pytest.raises(FloatingPointError, match="native_or_audit_failure"):
        a.solve([0., 0., 0.], record, lambda: None)
    assert record["path"][0]["state"]["temperature"] == [None]
    assert not record["target_reached"]
    json.dumps(record, allow_nan=False)


def test_unknown_branch_and_outside_prior_fail_before_solving(branches):
    (a, _), source, original, context = branches
    with pytest.raises(ValueError, match="explicit branch"):
        type(a)(a.column, context, original, source, "unknown", solver=a.solver)
    for parameters, segments in (([2., 0., 0.], 2), ([np.nan, 0., 0.], 2),
                                  ([0., 0.], 2), ([0., 0., 0.], True), ([0., 0., 0.], 0)):
        with pytest.raises(ValueError):
            a.solve(parameters, {}, lambda: None, segments=segments)


def test_endpoint_comparison_never_certifies_an_unreached_intermediate(branches):
    (a, _), _, _, _ = branches
    compare = importlib.import_module("check_rce_wasp18b_p8_branch_domain").compare
    row = {}
    a.solve([.1, .2, .3], row, lambda: None)
    assert compare(row, row)["passed"]
    failed = dict(row, target_reached=False)
    assert compare(failed, row) == dict(passed=False, reason="unresolved_target")


def test_resume_replays_exact_complete_paths_but_reruns_order_controls(branches):
    (a, _), _, _, _ = branches
    replay = importlib.import_module("resume_rce_wasp18b_p8_branch_domain").replaying_model
    target = np.array([.1, .2, .3])
    accepted = {}
    a.solve(target, accepted, lambda: None)
    a.audit = lambda *args: dict(finite_valid_returned_state=False)
    failed = {}
    with pytest.raises(FloatingPointError):
        a.solve(-target, failed, lambda: None)
    source = dict(runs=[dict(branches=[dict(evaluations=[accepted, failed,
                           dict(branch="A", target_reached=False, path=[])])])])

    class Model:
        branch = "A"

        def __init__(self):
            self.calls = 0

        def solve(self, parameters, record, save, *, segments=2):
            self.calls += 1
            record["fresh"] = True

    model = replay(Model, source, dict(sha256="checked-source"))()
    record = {}
    result = model.solve(target, record, lambda: None)
    assert result.converged and model.calls == 0
    assert record["state"] == accepted["state"] and record["replayed_from"]["sha256"] == "checked-source"
    record["state"]["temperature"][0] = -1
    assert accepted["state"]["temperature"][0] > 0
    with pytest.raises(FloatingPointError, match="replayed complete failure"):
        model.solve(-target, {}, lambda: None)
    model.solve(target, dict(target_index=0), lambda: None)
    model.solve(target+1e-12, {}, lambda: None)
    model.solve(target, {}, lambda: None, segments=1)
    assert model.calls == 3
