"""Check whether the two A C482 trajectories approach the same local extremum.

Projection is exact for the frozen Jacobian. Evaluated residuals are nonlinear
trial data. A fitted extremum does not certify a fold or rule out other roots.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
INDEX = Path("mceg/studies/wasp18b/corrected.json")
NODE = 169


def load(path):
    return json.loads(path.read_text())


def review():
    def record(path):
        path = path.resolve()
        name = str(path.relative_to(ROOT))
        archive[name] = sha256(path.read_bytes()).hexdigest()
        if name not in (str(INDEX), str(Path(__file__).resolve().relative_to(ROOT))):
            if archive[name] != study["archive"][name]:
                raise ValueError("Changed physical input")
        return path

    archive, results = {}, []
    record(Path(__file__))
    study = load(record(ROOT / INDEX))
    for key in study["archive"]:
        if not key.endswith("_a_c482.json"):
            continue
        data = load(record(ROOT / key))
        audit = load(record(ROOT / key.replace(".json", "_audit.json")))
        if not audit["evidence_audit_passed"] or audit["equilibrium_verified"] or data["equilibrium_verified"]:
            raise ValueError("Expected two audited unsuccessful trials")
        last = data["matrices"][-1]
        path = record(Path(last["measurements"]["path"]))
        if (archive[str(path.relative_to(ROOT))] != last["measurements"]["sha256"]
                or not all(item["passed"] for item in last["jvp_checks"])):
            raise ValueError("Invalid matrix")
        with np.load(path) as z:
            x, q, jac = (z[k] for k in ("log_temperature", "quantities", "jacobian"))
        n = len(x)
        mask = -q[n:]/1.e-8 < -q[1:n]/.1
        if n != 483 or mask[NODE-1]:
            raise ValueError("Expected a radiative front cell")
        rows = np.r_[0, np.where(mask, np.arange(n, 2*n-1), np.arange(1, n))]
        # Scale entropy rows before solving for the linear combination of
        # balance equations which cancels the other temperature columns.
        scale = np.r_[1., np.where(mask, 1.e5, 1.)]
        matrix = jac[rows] * scale[:, None]
        w = np.linalg.solve(matrix.T, np.eye(n)[NODE])
        w /= w[NODE]
        derivative = w @ matrix
        off = float(np.linalg.norm(np.delete(derivative, NODE)) / np.linalg.norm(derivative))
        if off > 1.e-7:
            raise ValueError("Failed to eliminate the other columns")
        # Any solution satisfying the unscaled tolerances must lie within
        # this projected bound, conditional on the matrix active set.
        limit = float(abs(w) @ (scale * np.r_[.1, np.where(mask, 1.e-8, .1)]))
        points = []
        for trial in data["trials"]:
            s = trial["state"]
            if not s["valid"] or s["active_connections"] != np.flatnonzero(mask).tolist():
                continue
            temp = s["temperature_K"][NODE]
            projection = float(w @ (scale * np.asarray(s["quantities"])[rows]))
            points.append((temp, projection, trial["index"]))
        fits = []
        origin = data["final_accepted_state"]["temperature_K"][NODE]
        for radius in (2., .7, .2):
            use = [(t, g, i) for t, g, i in points if abs(t - origin) < radius]
            if len({t for t, g, i in use}) < 3:
                raise ValueError("Insufficient trial span")
            t, g, idx = np.array(use).T
            a, b, c = np.polyfit(t-origin, g, 2)
            vertex = origin - .5*b/a
            departure = g - np.polyval([a, b, c], t-origin)
            fits.append(dict(radius_K=radius, trial_indices=idx.astype(int).tolist(),
                vertex_K=float(vertex), interior=bool(t.min() < vertex < t.max()),
                curvature_cgs_per_K2=float(2*a), vertex_cgs=float(c - .25*b*b/a),
                max_fit_error_cgs=float(np.max(abs(departure))), largest_observed_cgs=float(g.max())))
        results.append(dict(source=key, matrix_K=float(np.exp(x[NODE])),
            pressure_bar=data["pressure_nodes_bar"][NODE], relative_elimination_error=off,
            projected_tolerance_cgs=limit, fits=fits))
    if len(results) != 2:
        raise ValueError("Incomplete pair")
    return dict(schema="exojax.p8-a482-projection/1", node_index=NODE, model_sha256=study["model_sha256"],
        archive=archive, trajectories=results, scope="Frozen projection of existing nonlinear trials only.",
        equilibrium_verified=False, fold_verified=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review()
    with args.output.open("x") as stream:
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=stream)
