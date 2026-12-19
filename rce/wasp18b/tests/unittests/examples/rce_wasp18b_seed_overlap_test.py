"""Check sampling coverage, actual seed switches, and failed-overlap accounting."""

import importlib
from copy import deepcopy
from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def driver(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "continuation"))
    return importlib.import_module("check_rce_wasp18b_p8_seed_overlap")


@pytest.fixture
def grid():
    coordinates = np.array(list(product([-1., 0., 1.], [.2, .6, 1.2],
                                       [np.log(.1), np.log(.5), 0.])))
    return coordinates, coordinates.min(axis=0), coordinates.max(axis=0)


def test_stratified_design_covers_the_unchanged_box(driver, grid):
    coordinates, lower, upper = grid
    design = driver.make_design("prior", *grid)
    points = np.array([case["points"][0]["parameters"] for case in design])
    unit = (points - lower) / (upper - lower)
    assert np.all((unit > 0.) & (unit < 1.))
    for axis in range(3):
        np.testing.assert_array_equal(np.sort((12 * unit[:, axis]).astype(int)), np.arange(12))
    assert design == driver.make_design("prior", *grid)


def test_every_probe_crosses_one_nearest_seed_face(driver, grid):
    coordinates, lower, upper = grid
    design = driver.make_design("switch", *grid)
    assert len(design) == 6
    for case in design:
        points = np.array([point["parameters"] for point in case["points"]])
        orders = [driver.nearest(p, *grid) for p in points]
        np.testing.assert_array_equal(orders[0], orders[2][::-1])
        assert set(orders[0]) == set(orders[1])
        axis = case["axis"]
        np.testing.assert_allclose(points[1, axis],
                                   np.mean(coordinates[orders[1], axis]), atol=1e-14)
        np.testing.assert_allclose(points[2] - points[1], points[1] - points[0], atol=1e-14)
        assert np.count_nonzero(points[2] - points[0]) == 1


def attempt(*, valid=True, temperature=2000., mask=False):
    return dict(strict_root=valid, state=dict(converged=valid, status=0 if valid else 2,
                temperature=[temperature], bottom_temperature=2500., convective_mask=[mask]))


@pytest.mark.parametrize("first,second,selected,policy,overlap", [
    (attempt(valid=False), attempt(), 1, True, "unresolved_seed_failure"),
    (attempt(), attempt(valid=False), 0, True, "unresolved_seed_failure"),
    (attempt(valid=False), attempt(valid=False), None, False, "unresolved_seed_failure"),
    (attempt(), attempt(temperature=2000.01), 0, True, "agree"),
    (attempt(), attempt(temperature=2001.), 0, True, "disagree"),
    (attempt(), attempt(mask=True), 0, True, "disagree"),
])
def test_overlap_requires_two_valid_matching_roots(driver, first, second, selected, policy, overlap):
    result = driver.classify([first, second])
    assert result["selected_attempt"] == selected
    assert result["policy_passed"] == policy
    assert result["overlap"] == overlap


def test_failed_independent_audit_is_not_a_prediction(driver):
    bad = attempt()
    bad["strict_root"] = False
    result = driver.classify([bad, attempt()])
    assert result["selected_attempt"] == 0
    assert not result["policy_passed"]
    assert result["overlap"] == "unresolved_seed_failure"
    summary = driver.summarize([dict(name="failed", **result), dict(name="unfinished")])
    assert summary["completed_points"] == 1 and summary["failed_points"] == ["failed"]


def test_resume_preserves_completed_calls_and_requires_identical_inputs(driver):
    resume = importlib.import_module("resume_rce_wasp18b_p8_seed_overlap")
    failed = attempt(valid=False)
    initial = ([2200.], 2500., [False])
    failed.update(seed_case="fixed", audit={}, stop_reason="stage_budget_exhausted", stages=[dict(
        initial_temperature_K=initial[0], initial_bottom_temperature_K=initial[1],
        initial_convective_mask=initial[2], state=deepcopy(failed["state"]))])
    partial = dict(stages=[])
    parameters = [0., .6, -.7]
    cache = resume.completed_stages(dict(runs=[dict(parameters=parameters, attempts=[failed, partial])]))
    assert len(cache) == 1 and not cache[resume.request_key(parameters, initial)]["state"]["converged"]
    assert cache == resume.completed_stages(dict(runs=[dict(
        parameters=parameters, attempts=[dict(stages=deepcopy(failed["stages"]))])]))
    assert resume.request_key([1e-12, .6, -.7], initial) not in cache
    assert resume.request_key(parameters, ([2200.], 2500., [True])) not in cache
    failed["stages"][0]["state"]["temperature"] = [None]
    assert not resume.completed_stages(dict(runs=[dict(parameters=parameters, attempts=[failed])]))
