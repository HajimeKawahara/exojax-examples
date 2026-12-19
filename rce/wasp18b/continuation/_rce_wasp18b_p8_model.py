"""Deterministic host forward model for P8 prior and recovery checks."""

from contextlib import contextmanager

import numpy as np

from diagnose_rce_wasp18b_p8_initialization import ROOT, P7_READERS, pin, read, require
from diagnose_rce_wasp18b_p8_fallback import verify_historical_inputs


BANK_INPUTS = [ROOT / "results" / name for name in (
    "rce_wasp18b_p8_mask_retry_v2.json",
    "rce_wasp18b_p8_parameter_path_pilot.json",
    "rce_wasp18b_p8_relaxation_verification_s6.json",
    "rce_wasp18b_p8_targets_from_prior13.json",
)]
FIELDS = ("temperature", "bottom_temperature", "convective_mask")


def root_bank(original):
    """Collect exactly the original 27 cases, retaining all historical failures."""
    bank = {row["case"]["name"]: row for row in original["runs"] if row["state"]["converged"]}
    saved = [read(path) for path in BANK_INPUTS]
    for report in saved:
        require(report["status"].startswith("complete"), "Incomplete root evidence")
        verify_historical_inputs(report["inputs"])
    for row in saved[0]["runs"]:
        if row["state"]["converged"] and row["finite_valid_returned_state"]:
            bank[row["case"]["name"]] = row
    row = next(row for row in saved[1]["runs"] if row["case"]["name"] == "prior_02")
    require(row["target_reached"] and row["final_audit"]["finite_valid_returned_state"], "Invalid prior_02")
    require(row["path_steps"][-1]["parameters"] == row["case"]["parameters"], "Path endpoint changed")
    bank["prior_02"] = dict(case=row["case"], state=row["path_steps"][-1]["state"])
    for report in saved[2:]:
        for row in report["runs"]:
            if row.get("strict_root", row.get("strict_root_and_independent_flux", False)):
                if row["case"]["name"].startswith("prior_"):
                    bank[row["case"]["name"]] = row
    expected = {row["case"]["name"]: row["case"] for row in original["runs"]}
    require(set(bank) == set(expected) and len(bank) == 27, "The original 27 roots are required")
    for name, row in bank.items():
        require(row["case"] == expected[name] and row["state"]["converged"]
                and row["state"]["status"] == 0, f"Invalid bank entry: {name}")
    return [bank[name] for name in sorted(bank)]


@contextmanager
def accepted_coefficient_reader(column, report):
    """Adapt only the pinned P7 version comparison; retain all strict checks."""
    import exojax.opacity.diffgrid.io as reader

    for path, digest in P7_READERS.items():
        require(pin(ROOT / path)["sha256"] == digest, "P7 reader source changed")
    plan = column.resolved_stream
    for chunk in plan.chunks:
        for entry in chunk.values():
            require(read(entry.metadata_path)["exojax_version"] == "1.6", "Unexpected saved version")
    evidence = dict(saved_version="1.6", reads=0, restored=False,
        scope="P7 coefficient version comparison only; archive/schema/dtype/digest checks unchanged.")
    report["coefficient_compatibility"] = evidence
    original = reader._ensure_compatible_versions

    def accepted(version):
        require(version == "1.6", "Unexpected coefficient version")
        evidence["reads"] += 1

    reader._ensure_compatible_versions = accepted
    try:
        yield
    finally:
        reader._ensure_compatible_versions = original
        evidence["restored"] = True


class PreparedPreflightModel:
    """Use fixed nearest roots as seeds, never a previous evaluation's state.

    Distances are measured in the original box coordinates. Up to two seeds
    are tried in stable order. Mask continuation remains within each target;
    a failed attempt is recorded and never becomes another target's seed.
    """

    def __init__(self, column, context, original):
        import jax
        import jax.numpy as jnp
        from _rce_wasp18b_continuation import PreparedMaskContinuation
        from _rce_wasp18b_sensitivity import make_streamed_response
        from exojax.atm.rce_device import _dense_jacobian, _scaled_residual

        self.column, self.bank = column, root_bank(original)
        self.lower = np.asarray(original["configuration"]["prior_lower"])
        self.upper = np.asarray(original["configuration"]["prior_upper"])
        self.coordinates = np.asarray([row["case"]["parameters"] for row in self.bank])
        self.solver = PreparedMaskContinuation(column, jnp.asarray(self.coordinates[0]), max_stages=6)
        self.response = make_streamed_response(column)
        self.entropy = jax.jit(column.entropy)
        n = column.nodes.size

        def jacobian(values, mask):
            def residual(x):
                t, p = jnp.exp(x[:n]), x[n:]
                c = column.evaluate(t[:-1], t[-1], p)
                return _scaled_residual(c, mask, column.internal_flux,
                    column.solver_options["flux_atol"], column.solver_options["stability_atol"])
            return _dense_jacobian(residual, values, "sequential")

        self.jacobian = context.bind(jacobian, column)

    def solve(self, parameters, record, save):
        import jax.numpy as jnp
        from rce_wasp18b_validation import serializable

        distance = np.sum(((self.coordinates - parameters) / (self.upper - self.lower)) ** 2, axis=1)
        order = np.argsort(distance, kind="stable")[:2]
        record["parameters"], record["attempts"] = np.asarray(parameters).tolist(), []
        for index in order:
            seed = self.bank[index]
            attempt = dict(seed_case=seed["case"]["name"], stages=[])
            record["attempts"].append(attempt)
            self.solver.initial_state = tuple(jnp.asarray(seed["state"][field]) for field in FIELDS)

            def on_stage(stage):
                attempt["stages"].append(serializable(stage))
                save()
                print(f"seed={attempt['seed_case']} stage={stage['index']} {stage['status_name']}", flush=True)

            returned = self.solver.run(jnp.asarray(parameters), on_stage=on_stage)
            state = returned.state
            attempt["stop_reason"] = returned.stop_reason
            record["state"] = serializable(state._asdict())
            if bool(state.converged) and int(state.status) == 0:
                require(bool(state.physics_valid) and bool(state.domain_valid), "Invalid converged state")
                save()
                return state
        raise FloatingPointError("Both deterministic seed attempts failed inside the study box")

    def predict(self, parameters, record, save, *, derivatives=False):
        import jax
        import jax.numpy as jnp

        state = self.solve(parameters, record, save)
        nodes = jnp.r_[state.temperature, state.bottom_temperature]
        p = jnp.asarray(parameters)
        if derivatives:
            matrix = np.asarray(jax.block_until_ready(self.jacobian(jnp.r_[jnp.log(nodes), p], state.convective_mask)))
            require(np.all(np.isfinite(matrix)), "Nonfinite implicit Jacobian")
            a, b = matrix[:, :nodes.size], matrix[:, nodes.size:]
            dlogt = np.linalg.solve(a, -b)
            error = np.max(np.abs(a @ dlogt + b), axis=0) / (1e-10 + 1e-8*np.max(np.abs(b), axis=0))
            require(np.all(np.isfinite(error)) and np.max(error) <= 1, "Inaccurate implicit solve")
            margin = np.where(state.convective_mask,
                np.asarray(state.convective_flux)[1:] / self.column.solver_options["flux_atol"],
                -np.asarray(state.stability_residual) / self.column.solver_options["stability_atol"])
            require(np.all(margin > 1), "Convective switching surface")
            prediction, jacobian, diagnostic = self.response(nodes, p, np.asarray(nodes)[:, None] * dlogt)
            record.update(implicit_linear_error=error.tolist(), complementarity_margin=margin.tolist(),
                          spectral_derivative_diagnostics=diagnostic, spectral_jacobian=jacobian.tolist())
        else:
            chemistry = self.entropy(nodes, p[0], p[1]).chemistry
            plan = self.column.resolved_stream
            flux = plan.top_flux(self.column, nodes[:-1], nodes[-1], p, chemistry)
            prediction = np.asarray(plan.prediction(self.column, flux, resolving_power=700.))
            jacobian = None
        require(prediction.shape == (121,) and np.all(np.isfinite(prediction)), "Invalid 121-bin prediction")
        record["prediction"] = prediction.tolist()
        save()
        return prediction, jacobian
