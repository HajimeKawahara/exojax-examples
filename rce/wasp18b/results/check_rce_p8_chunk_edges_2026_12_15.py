"""Propagate either copy of each shared line-table coordinate to the detector.

The original assembly uses the last sample of the preceding chunk. Test
the first sample of the next chunk and bound arbitrary choices pointwise
with the absolute values of the 83 measured detector columns.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from analyze_rce_p8_line_tables_2026_12_15 import ROOT, instrument, pin, read, require, verify

STUDY = ROOT/"mceg/studies/wasp18b"


def joins(path, check, operator):
    data = read(path)
    archive = check["archive"]
    branch = data["branch"]
    proof = check["branches"][branch]
    require(archive[str(path.relative_to(ROOT))] == pin(path)["sha256"]
            and data["samples"] == proof["samples"] == 681951
            and data["model_sha256"] == proof["model_sha256"]
            and len(data["chunks"]) == proof["chunks"] == 84 and not data["parents"]
            and data["order"][0] == "native" and check["cell_source"], "Different line experiment")
    first, changes, coords, scale = [], [], [], []
    last = 0
    for i, item in enumerate(data["chunks"]):
        f = verify(item)
        require(archive[str(f.relative_to(ROOT))] == item["sha256"], "Unaudited chunk")
        with np.load(f) as z:
            nu, flux = z["nu"], z["flux"]
            require(i == z["index"] and flux.shape == (5, 4, len(nu)) and np.isfinite(flux).all()
                    and np.array_equal(nu, operator["nu"][last:last+len(nu)]), "Changed shared coordinate")
        if i:
            coords.append(last)
            changes.append(flux[..., 0]-previous)
            scale.append(np.maximum(1., abs(flux[..., 0])))
        first.append(flux[0, :, int(i != 0):])
        previous = flux[..., -1]
        last += len(nu)-1
    scaled = abs(np.asarray(changes))/np.asarray(scale)
    require(last+1 == data["samples"] and float(scaled.max()) == proof["maximum_scaled_seam_difference"],
            "Different duplicate discrepancies")
    return data, np.array(coords), np.stack(changes, axis=-1), np.concatenate(first, axis=-1)


def detector(operator, coords):
    # The detector is linear in the planetary flux at fixed stellar flux.
    require(len(coords) == len(set(coords)) == 83, "Repeated connection")
    unit = np.zeros((len(coords), len(operator["nu"])))
    unit[np.arange(len(coords)), coords] = 1.
    control, matrix = instrument.saved.replay(dict(operator, spectra=unit[:1], tangents=unit), 700.)
    require(np.array_equal(control[0], matrix[:, 0]) and matrix.shape == (121, 83)
            and np.isfinite(matrix).all(), "Invalid detector response")
    return matrix


def estimate(reference, change, matrix, obs):
    s = np.asarray(obs.uncertainty)
    # Use the absolute response to allow a different sign at every join.
    delta = (change@matrix.T)/s
    limit = (abs(change)@abs(matrix.T))/s
    require(np.all(np.abs(delta) <= limit*(1.+2.e-13)), "Broken absolute bound")
    f, j = reference[0], reference[1:]/s
    residual = (obs.fp_fs-f)/s
    df, dj = limit[0], limit[1:]
    gradient = abs(j)@df+dj@(abs(residual)+df)
    relative = np.linalg.norm(dj, axis=1)/np.linalg.norm(j, axis=1)
    return dict(peak_sigma=float(df.max()), norm_sigma=float(np.linalg.norm(df)),
                relative_response=relative.tolist(), log_likelihood=float((abs(residual)+.5*df)@df),
                score=gradient.tolist(), all_next_norm_sigma=float(np.linalg.norm(delta[0])),
                within_spectral_budget=bool(df.max() < .1 and np.linalg.norm(df) < .3))


def assess(files, evidence):
    proof = read(evidence)
    archive = dict(proof["archive"])
    require(len(files) == len(proof["branches"]) == 2, "Expected two profiles")
    for key, digest in archive.items():
        verify(dict(path=str(ROOT/key), sha256=digest))
    operator, obs, control = instrument.anchor()
    require(proof["operator"] == control, "Different response control")
    for path in (evidence, Path(__file__), Path(instrument.saved.__file__), Path(instrument.__file__),
                 ROOT/"examples/_rce_observation.py", ROOT/"examples/_rce_wasp18b.py"):
        require(archive.setdefault(str(path.relative_to(ROOT)), pin(path)["sha256"]) == pin(path)["sha256"],
                "Changed response implementation")
    result = {}
    for path in files:
        run, coords, differences, original = joins(path, proof, operator)
        name = run["branch"]
        require(name not in result, "Repeated profile")
        if not result:
            edges = coords
            matrix = detector(operator, coords)
        require(np.array_equal(coords, edges), "Different connections")
        rows = np.array(run["data"])
        switched = original.copy()
        switched[:, coords] += differences[0]
        spectra, response = instrument.saved.replay(dict(operator, spectra=switched[:1], tangents=switched[1:]), 700.)
        actual = np.vstack((spectra, response.T))
        prediction = rows[0]+differences[0]@matrix.T
        error = float(np.max(abs(actual-prediction)/obs.uncertainty))
        require(error < 1.e-8, "All-next assembly disagrees with detector columns")
        result[name] = dict(replay_sigma=error, differing=int(np.any(differences, axis=(0, 1)).sum()),
            choices={k: estimate(row, d, matrix, obs) for k, row, d in
                     zip(run["order"], rows, differences, strict=True)})
    return dict(schema="exojax.p8-line-boundaries/1", archive=archive, branches=result, positions=edges.tolist(),
                scope="Either stored value at each repeated coordinate. Interior line samples remain fixed.",
                global_convergence=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("files", type=Path, nargs=2)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = assess([f.resolve() for f in args.files], args.evidence.resolve())
    if args.output:
        with args.output.open("x") as out:
            print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False), file=out)
    for key, item in result["branches"].items():
        print(key, item["differing"], item["replay_sigma"], item["choices"]["native"])
