"""Select the verified gas retry only while preparing the P7 column."""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import exogibbs.api.equilibrium as gas

import _rce_p7_cpu_2026_12_15 as setup
import element_basis
from preflight_rce_wasp18b_p8_opacity_completion import ROOT, pin, read, require, verify


CONTROL = ROOT / "results/rce_p7_gas_2026_12_15.json"
FILES = [__file__, element_basis.__file__, CONTROL]


def inputs():
    report = read(CONTROL)
    require(report["passed"] and report["derivative"]["passed"] and report["tolerance"] == 3.e-14
            and report["original_kkt"] <= report["tolerance"] and not report["centered"]["invalid"]
            and pin(element_basis.__file__) in report["inputs"], "Missing P7 gas controls")
    for item in report["inputs"]:
        verify(item)
    return [*map(pin, FILES), *report["inputs"]]


@contextmanager
def opened(report, checkpoint):
    profile = gas.equilibrium_profile
    bounds = tuple(read(setup.SAVED)["domains"]["temperature_K"])
    solver = element_basis.with_centering(profile, gas.equilibrium, gas.EquilibriumInit, bounds)
    with ExitStack() as stack:
        # prepare_chemistry binds a local import. Release the temporary binding
        # before compiling or evaluating any solver, including the native one.
        with patch.object(gas, "equilibrium_profile", solver):
            bundle = stack.enter_context(setup.opened(report, checkpoint))
        require(profile is gas.equilibrium_profile and tuple(bundle[0].temperature_range) == bounds,
                "Changed chemistry binding or physical domain")
        report.update(chemical_retry=pin(CONTROL), gas_binding_restored=True)
        yield bundle
