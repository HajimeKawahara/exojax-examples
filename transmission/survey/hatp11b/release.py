"""Single scoring entry point for the reserved visit. Default is a dry preflight."""
import os
import sys

from astropy.io import fits
import jax.numpy as jnp
import numpy as np
import requests

import gate
from acquire import MAST
from depth import derive, combine
from exposure import assemble, quality, open_segments
from intake import VISITS, filenames
from photometry import estimate_white
from predict import geometry, joint_score
from trial import WORK, OUT, read, save, digest


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fixed_support(data, design, detector):
    keep = design["det"] == detector
    pix = design["pixel"][keep]
    at = {p:i for i,p in enumerate(data["pixel"])}
    require(all(p in at for p in pix), "Missing a required nominal pixel")
    idx = [at[p] for p in pix]
    error = (data["wave"][idx]-design["wave"][keep])/design["width"][keep]
    require(np.max(abs(error)) <= 1., "Nominal wavelength failure")
    data["y"] = data["y"][:,idx]
    data["noise"] = data["noise"][idx]
    for name in ("pixel", "wave", "width"):
        data[name] = design[name][keep]
    y = data["y"]
    data["white"] = np.nansum(y/data["noise"]**2,axis=1)/np.sum(np.isfinite(y)/data["noise"]**2,axis=1)
    return data, float(np.max(abs(error)))


def score_all(root, design, y):
    with np.load(root/"forecast.npz") as f:
        temp, planet, colors, runs, w = (f[k] for k in ("temp","planet","colors","runs","logw"))
    variants = np.unique(runs)
    require(len(variants) >= 2, "No replicate comparison")
    weights = np.column_stack([w]+[np.where(runs[:,None]==v, w, -np.inf) for v in variants])
    def run(shift=0, matched=False, order=6):
        proj = geometry(design, "H", shift, matched)
        for block in proj:
            block.source = jnp.asarray(block.source)
            block.matrix = jnp.asarray(block.matrix)
        return joint_score(y,proj,planet,temp,colors,weights,order)
    primary = run()
    alt = run(order=12)
    paired = {}
    for k in (-8,8):
        direct = run(k,True)["delta"][-1]
        displaced = run(k,False)["delta"][-1]
        paired[str(k)] = dict(matched=direct.tolist(), displaced=displaced.tolist(),
                              passed=bool(direct[1]>displaced[1]))
    delta = primary["delta"][-1].reshape(1+len(variants),3)
    se = np.std(delta[1:],axis=0,ddof=1)/np.sqrt(len(variants))
    drift = float(abs(alt["delta"][-1,1]-delta[0,1]))
    spread = float(np.ptp(delta[1:,1]))
    cutoff = read(root/"power.json")["threshold"]
    stable = (spread <= .5 and drift <= .5 and primary["ess"][-1,2:4].min() >= 100 and
              primary["peak"][-1,2:4].max() <= .05 and all(v["passed"] for v in paired.values()))
    significant = bool(delta[0,1] > cutoff + 2.*se[1])
    return dict(result="inconclusive" if not stable else "improved" if significant else "not established",
                delta=delta[0].tolist(), difference=float(delta[0,1]-delta[0,0]), se=se.tolist(),
                spread=spread, quadrature_drift=drift, cutoff=cutoff, controls=paired,
                complete={k:v.tolist() for k,v in primary.items()})


def run(mode):
    if mode == "check":
        gate.preflight()
        print("Preflight passed. No validation data accessed.")
        return
    if mode != "score" or OUT is None:
        raise ValueError("Use an isolated registered scoring trial")

    def consume(root, out):
        # No request or access to any file in this visit is possible before gate.once.
        rows = read(WORK/"intake1/G2.json")
        require(sorted(r["filename"] for r in rows) == sorted(filenames("G2")), "Wrong activity")
        with np.load(WORK/"design1/nominal.npz") as f:
            nominal = dict(f)
        receipt = {}
        for row in rows:
            name = row["filename"]
            require(row["visit_id"] == VISITS["G2"][0], "Wrong visit identity")
            file = out / name
            with requests.get(MAST, params={"uri":"mast:JWST/product/"+name}, stream=True,
                              allow_redirects=False, timeout=(30,180)) as resp:
                require(resp.status_code == 200, "Unavailable validation segment")
                with file.open("xb") as stream:
                    for buf in resp.iter_content(2**20):
                        stream.write(buf)
            require(file.stat().st_size == row["fileSize"] and digest(file,"md5") == row["checksum"],
                    "Incomplete validation file")
            file.chmod(0o400)
            with fits.open(file) as h:
                header = h[0].header
                for field in ("visit_id","detector","intstart","intend","cal_ver","crds_ctx"):
                    require(header[field.upper()] == row[field], "Mismatched calibration or exposure")
            receipt[name] = digest(file)
        save(out/"segments.json", receipt)
        records = {}
        results = []
        for i,det in enumerate(VISITS["G2"][2],1):
            raw = assemble(open_segments(out,rows,det),det,VISITS["G2"][-1])
            data, qc = quality(*raw[:-1],det)
            data, drift = fixed_support(data, nominal, i)
            light, fit = estimate_white(data,det)
            result, info = derive(data,light,det)
            keep = nominal["det"] == i
            scale = float(np.median(result["sigma"]*([1.03,1.09][i-1])/nominal["sigma"][keep]))
            require(info["validation"] and .8 <= scale <= 1.25 and fit["peaks"][-1] < 5.,
                    "Failed validation noise or white diagnostic")
            records[det] = dict(qc=qc, fit=fit, covariance=info, sigma_ratio=scale, drift=drift)
            results.append(result)
        data = combine(results)
        require(np.array_equal(data["pixel"],nominal["pixel"]) and
                np.array_equal(data["det"],nominal["det"]), "Invalid scored support")
        np.savez(out/"observation.npz", **data)
        save(out/"extraction.json", records)
        save(out/"scores.json", score_all(root, nominal, data["y"]))
        save(out/"access.json", read(gate.LEDGER))

    gate.once(OUT, consume)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) == 2 else "check")
