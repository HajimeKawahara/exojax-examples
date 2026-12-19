"""Keep resumed work tied to exact inputs and completed thermal candidates."""

import importlib
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest


@pytest.fixture
def module(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    for path in (root / "continuation", root / "examples", Path(__file__).resolve().parent):
        monkeypatch.syspath_prepend(str(path))
    return importlib.import_module("_rce_wasp18b_p8_repair_replay")


def cache(module):
    result = module.CheckedReplay.__new__(module.CheckedReplay)
    result.native, result.thermal = {}, {}
    result.report = dict(native_cache_hits=0, thermal_cache_hits=0)
    return result


def test_cache_key_includes_parameters_shape_and_dtype(module):
    p = np.array([0., .5, -.2], dtype=np.float64)
    initial = (np.array([2000., 2200.]), np.array(2500.), np.array([False, True]))
    key = module.key(p, initial)
    assert key == module.key(p.copy(), [x.copy() for x in initial])
    assert key != module.key(p + 1e-10, initial)
    assert key != module.key(p.astype(np.float32), initial)
    assert key != module.key(p, [initial[0][None, :], *initial[1:]])
    assert key != module.key(p, [*initial[:2], initial[2].astype(int)])


def test_only_identical_completed_native_calls_are_replayed(module):
    from exojax.atm.rce_device import RceStatus
    from rce_wasp18b_deferred_mask_test import returned
    from rce_wasp18b_validation import serializable

    p = jnp.array([.1])
    initial = (jnp.array([2000.]), jnp.array(2500.), jnp.array([False]))
    expected = returned(initial, RceStatus.CONVERGED, shift=0.)
    stage = dict(initial_temperature_K=[2000.], initial_bottom_temperature_K=2500.,
                 initial_convective_mask=[False], state=serializable(expected._asdict()), seconds=10.)
    replay = cache(module)
    # Use the actual request dtype, as the GPU reports do with x64 enabled.
    request = module.key(p, initial)
    replay.native[request] = dict(state=stage["state"], source=dict(path="checked.json"), seconds=10.)
    calls, observed = [], []

    def native(parameters, seed):
        calls.append(parameters)
        return expected

    solver = SimpleNamespace(solve=native)

    def run(parameters, on_stage):
        state = solver.solve(parameters, initial)
        on_stage(dict(state=serializable(state._asdict())))
        return state

    solver.run = run
    replay.wrap_native(solver)
    assert bool(solver.run(p, observed.append).converged)
    assert not calls and replay.report["native_cache_hits"] == 1
    assert observed[-1]["replayed_from"] == dict(path="checked.json")
    solver.run(p + .1, observed.append)
    assert len(calls) == 1 and "replayed_from" not in observed[-1]


def test_incomplete_thermal_trace_cannot_be_replayed(module):
    replay = cache(module)
    replay.add_thermal([0.], {}, dict(evaluations=[{}]), {})
    assert not replay.thermal


def test_completed_thermal_seed_requires_the_original_mask(module):
    replay = cache(module)
    state = dict(temperature=[2000.], bottom_temperature=2500., convective_mask=[True])
    thermal = dict(parameters=[0.], constrained=True, fixed_convective_mask=[True],
                   candidate_temperature_K=[2100., 2500.], candidate_convective_mask=[True],
                   stop_reason="fixed_mask_root")
    replay.add_thermal([0.], state, thermal, {})
    assert len(replay.thermal) == 1
    invalid = deepcopy(thermal)
    invalid["fixed_convective_mask"] = [False]
    with pytest.raises(ValueError, match="mask changed"):
        replay.add_thermal([0.], state, invalid, {})


def test_model_selection_is_not_replaced_by_an_alternate_repaired_seed(module):
    driver = importlib.import_module("check_rce_wasp18b_p8_repaired_seeds")
    failed, success = dict(converged=False, status=4), dict(converged=True, status=0)
    row = dict(attempts=[dict(seed_case="first", stages=[dict(state=failed)],
                              repairs=[dict(state=success)]),
                         dict(seed_case="second", stages=[dict(state=success)])])
    assert driver.selected_attempt(row, True) == 1
    assert driver.final_state(row["attempts"][0]) is success
    row["repair_seed_case"] = "first"
    assert driver.selected_attempt(row, True) == 0
    assert driver.selected_attempt(row, False) is None


def test_summary_requires_both_native_acceptance_and_independent_flux(module):
    analyzer = importlib.import_module("analyze_rce_wasp18b_p8_repaired_seeds")
    state = dict(converged=True, status=0, domain_valid=True, physics_valid=True,
                 scaled_residual=[0., 0.], radiative_flux=[10., 8.], convective_flux=[0., 2.])
    audit = dict(finite_valid_returned_state=True, broadband_flux=dict(net=[10., 8.]))
    attempt = dict(state=state, audit=audit)
    assert analyzer.strict_root(attempt, .1, 10.)
    state["converged"] = False
    assert not analyzer.strict_root(attempt, .1, 10.)
    state["converged"] = True
    audit["broadband_flux"]["net"] = [10.2, 8.]
    assert not analyzer.strict_root(attempt, .1, 10.)
    audit["broadband_flux"]["net"] = [10., 8.]
    state["convective_flux"] = [0., 1.]
    assert not analyzer.strict_root(attempt, .1, 10.)


def test_summary_preserves_a_direct_success_before_recovery(module):
    analyzer = importlib.import_module("analyze_rce_wasp18b_p8_repaired_seeds")
    failed, success = dict(converged=False, status=4), dict(converged=True, status=0)
    row = dict(attempts=[dict(stages=[dict(state=failed)], state=success),
                         dict(stages=[dict(state=success)], state=success)])
    assert analyzer.selection(row) == 1
    row["attempts"][1]["stages"] = [dict(state=failed)]
    assert analyzer.selection(row) == 0
