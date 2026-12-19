"""Exercise recovery and failure accounting before expensive real-column runs."""

from contextlib import contextmanager, nullcontext
import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


@pytest.fixture
def preflight(monkeypatch):
    root = Path(__file__).resolve().parents[3]
    monkeypatch.syspath_prepend(str(root / "continuation"))
    monkeypatch.syspath_prepend(str(root / "examples"))
    driver = importlib.import_module("check_rce_wasp18b_p8_preflight")
    truth = np.array([0., .6, -.7])
    wavelength = np.linspace(-1., 1., 121)
    jacobian = 1e-3*np.stack((np.ones(121), wavelength, wavelength**2), axis=1)

    class Model:
        fail = False

        def __init__(self, *unused):
            self.lower, self.upper = np.array([-1., .2, -2.3]), np.array([1., 1.2, 0.])
            self.bank = [dict(case=dict(name="analytic", parameters=truth.tolist()), state={})]
            self.solver = SimpleNamespace(compile_seconds=0.)

        def solve(self, parameters, record, save):
            if self.fail and parameters[0] > .7:
                raise FloatingPointError("Deliberate numerical failure within the prior")
            record["state"] = dict(temperature=parameters.tolist(), bottom_temperature=2.,
                                   convective_mask=[False], radiative_flux=[1., 1.])

        def predict(self, parameters, record, save, *, derivatives=False):
            self.solve(parameters, record, save)
            prediction = .002 + jacobian @ (parameters-truth)
            record["prediction"] = prediction.tolist()
            return prediction, jacobian if derivatives else None

    @contextmanager
    def prepared(report):
        column = SimpleNamespace(observation=SimpleNamespace(uncertainty=np.full(121, 1e-6)))
        yield column, None, dict(configuration=dict(parameters=truth.tolist()))

    monkeypatch.setattr(driver, "prepared", prepared)
    monkeypatch.setattr(driver, "PreparedPreflightModel", Model)
    monkeypatch.setattr(driver, "accepted_coefficient_reader", lambda *args: nullcontext())
    return driver, Model


@pytest.mark.parametrize("noise", ["none", "observed"])
def test_multistart_recovery_orchestration(preflight, noise):
    driver, _ = preflight
    args = SimpleNamespace(mode="recovery", seed=20261014, max_seconds=0,
                           noise=noise, max_evaluations=20, count=4)
    report = dict(runs=[])
    driver.run(args, report, lambda: None)
    assert report["status"] == "complete" and report["passed"]
    assert len(report["runs"]) == 3 and not report["hmc_ready"]
    assert all(row["status"] > 0 and row["uncertainty"]["rank"] == 3 for row in report["runs"])


def test_failed_prior_draw_is_retained_without_resampling(preflight):
    driver, model = preflight
    model.fail = True
    args = SimpleNamespace(mode="prior", seed=20261014, max_seconds=0, count=4)
    report = dict(runs=[])
    driver.run(args, report, lambda: None)
    assert report["status"] == "complete" and not report["passed"]
    assert len(report["runs"]) == len(report["draws"]) == len(report["evaluations"]) == 4
    assert sum(row["passed"] for row in report["runs"]) == 3
    assert report["evaluations"][1]["status"] == "failed"
    assert "prediction_quantiles" not in report and not report["hmc_ready"]


def test_resume_reuses_only_identical_valid_evaluations(preflight):
    _, base = preflight
    resume = importlib.import_module("resume_rce_wasp18b_p8_preflight")
    parameters = np.array([0., .6, -.7])
    prior = dict(parameters=parameters.tolist(), derivatives=False, status="valid",
                 state=dict(converged=True, status=0), prediction=[.123]*121)
    model = resume.replaying_model(base, dict(evaluations=[prior]), dict(sha256="snapshot"))()
    record = {}
    predicted, _ = model.predict(parameters, record, lambda: None)
    np.testing.assert_array_equal(predicted, .123)
    assert record["replayed_from"]["sha256"] == "snapshot"
    record["prediction"][0] = 0.
    assert prior["prediction"][0] == .123
    changed, _ = model.predict(parameters + 1e-10, {}, lambda: None)
    assert not np.array_equal(changed, predicted)
    _, jacobian = model.predict(parameters, {}, lambda: None, derivatives=True)
    assert jacobian.shape == (121, 3)

    prior.pop("status")
    prior["state"].update(domain_valid=True, physics_valid=True)
    timed_out = resume.replaying_model(base, dict(status="time_budget", evaluations=[prior]), {})()
    recovered, _ = timed_out.predict(parameters, {}, lambda: None)
    np.testing.assert_array_equal(recovered, .123)
    prior.pop("prediction")
    incomplete = resume.replaying_model(base, dict(status="time_budget", evaluations=[prior]), {})()
    fresh, _ = incomplete.predict(parameters, {}, lambda: None)
    assert not np.array_equal(fresh, recovered)
