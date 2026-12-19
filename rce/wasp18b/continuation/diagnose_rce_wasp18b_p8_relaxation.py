"""Try bounded thermal relaxation from the saved radiative minimax stalls.

Use the merit pilot's pinned model, domain, and strict root checks. Replace
least-squares descent with linearly implicit cooling steps in log temperature.
These steps may increase the residual norm; acceptance limits their nonlinear
model error instead. The positive diagonal scaling defines an artificial time,
not a physical atmospheric evolution or an equilibrium acceptance criterion.
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import diagnose_rce_wasp18b_p8_merit as pilot
from diagnose_rce_wasp18b_p8_initialization import ROOT, now, pin, require


def relax(fun, x0, *, jac, bounds, max_nfev, trace=None, **unused):
    """Solve (J + damping * diag(row_norm)) step = -cooling residual."""
    x = x0.copy()
    f = fun(x)
    matrix = jac(x)
    nfev, njev, damping = 1, 1, 1.0
    history = [] if trace is None else trace
    message = "Bounded relaxation evaluation budget exhausted"
    while nfev < max_nfev:
        scale = np.maximum(np.max(np.abs(matrix), axis=1), np.finfo(float).tiny)
        a, b = matrix / scale[:, None], f / scale
        # Keep the implicit step on the forward-time side of unstable modes.
        minimum_real_eigenvalue = float(np.min(np.linalg.eigvals(a).real))
        damping = max(damping, -minimum_real_eigenvalue + 1e-4)
        step = np.linalg.solve(a + damping * np.eye(x.size), -b)
        require(np.all(np.isfinite(step)), "Nonfinite relaxation step")
        # The shared runner maps x to log(T) with scale 0.05.
        step /= max(1., float(np.max(np.abs(step))))
        trial_x = x + step
        record = dict(damping=damping, minimum_real_eigenvalue=minimum_real_eigenvalue,
                      max_log_temperature_step=0.05 * float(np.max(np.abs(step))))
        history.append(record)
        if np.any(trial_x <= bounds[0]) or np.any(trial_x >= bounds[1]):
            record.update(accepted=False, rejection="temperature_domain")
            damping *= 4
            if damping > 1e10:
                message = "Temperature domain blocked further relaxation"
                break
            continue
        trial_f = fun(trial_x)
        nfev += 1
        finite = np.all(np.isfinite(trial_f))
        error = (float(np.linalg.norm((trial_f-f-matrix@step)/scale))
                 / max(float(np.linalg.norm(b)), float(np.linalg.norm(a@step)), 1e-30)
                 if finite else np.inf)
        accepted = finite and error <= 0.25
        record.update(accepted=bool(accepted), relative_model_error=error if finite else None)
        print(f"relaxation trial={nfev} damping={damping:.6g} "
              f"model_error={error:.6g} accepted={accepted}", flush=True)
        if accepted:
            x, f = trial_x, trial_f
            matrix = jac(x)
            njev += 1
            damping = max(1e-8, damping * (0.5 if error < 0.1 else 1.0))
        else:
            damping *= 4
            if damping > 1e10:
                message = "Nonlinear model error blocked further relaxation"
                break
    # The shared runner independently checks the native residual and physics.
    return SimpleNamespace(status=0, message=message,
        optimality=float(np.linalg.norm(matrix.T @ f, ord=np.inf)), nfev=nfev, njev=njev)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-evaluations", type=int, default=70)
    parser.add_argument("--max-seconds", type=float, default=1200)
    args = parser.parse_args()
    require(args.max_evaluations > 0 and 0 < args.max_seconds <= 1500, "Invalid pilot budgets")
    args.merits = ["heating"]
    temporary = args.output.with_name(args.output.name + ".tmp")
    require(not os.path.lexists(args.output) and not os.path.lexists(temporary),
            "Preserve existing outputs")
    report = dict(schema_version="exojax.p8-relaxation-pilot/1", status="preparing",
        created_utc=now(), inputs=[pin(args.input), pin(__file__), pin(pilot.__file__),
            pin(ROOT / "continuation/diagnose_rce_wasp18b_p8_fallback.py")], cases=[],
        maximum_evaluations=args.max_evaluations, maximum_seconds=args.max_seconds,
        scope="Artificial-time fixed-mask thermal relaxation; native RCE acceptance unchanged.")

    def save():
        report["updated_utc"] = now()
        with temporary.open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
        temporary.replace(args.output)

    with args.output.open("x") as stream:
        json.dump(report, stream)
    def optimizer(*values, **options):
        trace = []
        report["cases"][-1]["relaxation_trials"] = trace
        return relax(*values, trace=trace, **options)

    original = pilot.least_squares
    pilot.least_squares = optimizer
    try:
        pilot.run(args, report, save)
    except BaseException as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        pilot.least_squares = original
        report["finished_utc"] = now()
        save()


if __name__ == "__main__":
    main()
