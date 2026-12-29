"""Engine change at fixed atmospheric states on the identical G395H grid."""
import json
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np

import joint
from observations import Observation, inputs, means, total


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g = inputs()
    c = total(g, "correlated")
    y = np.load(joint.ROOT/"score/released.npy")
    raw = Observation(y, c, g["wave"], mask=g["use"])
    reduced = means(g, c)
    old = joint.read("jointGrid/fits.npz")
    temps = [430,480,530,580,630,680]
    tables, model, pressure = joint.compile_grid(temps, g, {})
    f = np.ones((7, len(pressure)))
    stats = {}
    for t in temps:
        xs = tuple(map(jnp.asarray, tables.pop(t)))
        for label in ["columns_uniform", "means_uniform", "columns_grey"]:
            key = f"{label}_{t}"
            p = old[key+"_p"]
            a = old[key+"_y"][:len(y)]
            b = np.asarray(model(p, f, xs))
            delta = b-a
            stats[key] = dict(max_ppm=float(abs(delta).max()), rms_ppm=float(np.mean(delta**2)**.5))
            for k, o in [("native",raw), ("means",reduced)]:
                stats[key][k] = dict(norm=float(np.linalg.norm(o.white(o.observe(delta)))),
                                     dlogL=float(o.logp(b)-o.logp(a)))
            print(key,stats[key],flush=True)
    out.with_name("change.json").write_text(json.dumps(stats,indent=2))
    out.write_text(json.dumps(dict(summary="Fixed-state engine comparison on the previous G395H grid only.",
        metrics=dict(max_ppm=dict(value=max(v["max_ppm"] for v in stats.values()),unit="ppm"),
                     max_distance=dict(value=max(v["native"]["norm"] for v in stats.values()),unit="sigma")))))


if __name__ == "__main__":
    run()
