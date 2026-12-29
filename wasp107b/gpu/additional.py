"""Compare MIRI and G395H responses to the same SO and PH3 abundances."""
import json
import os
from pathlib import Path

import jax.numpy as jnp
import numpy as np

from dust import extended
from forecast import ROOT, read
from joint import Joint, compile_grid, layer_profile
from model import HIGH, LOW, SCALE
from observations import inputs
from retrieval import fit, output_metrics


def run():
    out = Path(os.environ["MCEG_RESULT"])
    g, y, data = inputs(), np.load(ROOT / "score/released.npy"), extended()
    obs = {k: Joint(g, y, data, k) for k in ("columns", "means")}
    start = read("jointDust/fits.npz")
    ref = read("isoNative/fits.npz")
    temps = [430, 480, 530, 580, 630]
    tables, predict, pressure = compile_grid(temps, g, data, additional=("SO", "PH3"))
    loss, _ = layer_profile(pressure, float(ref["cloud_bar"]), "SO2loss1")
    scale = SCALE[12:14]
    free = [0, *range(2, 12), 14]
    cases = dict(smooth=[], SO=[12], PH3=[13], both=[12, 13], budget=[12, 13],
                 loss=[], lossBoth=[12, 13])
    values, info, results = {}, {}, {}
    for t in temps:
        xs = tuple(map(jnp.asarray, tables.pop(t)))
        for mode, experiment in obs.items():
            for name, indices in cases.items():
                if mode == "means" and name not in ("smooth", "both", "loss", "lossBoth"):
                    continue
                tag = mode + "_" + name
                key = tag + "_" + str(t)
                factors = loss if name.startswith("loss") else ref["uniform_f"]
                def model(p):
                    state = p.copy()
                    state[12:14] = 0.
                    return np.asarray(predict(state, factors, xs, trace=10.**(p[12:14] / scale)))
                low, high = LOW.copy(), HIGH.copy()
                low[12:14], high[12:14] = -12. * scale, np.log10(.003) * scale
                if name == "budget":
                    high[12:14] = (np.log10(86.) + np.array([7.12, 5.41]) - 12.) * scale
                trials = []
                for i, initial in enumerate((-6.5, -4.)):
                    p = start["columns_smooth_" + str(t) + "_p"].copy()
                    if i:
                        p = values.get(tag + "_best", ref["uniform_p"]).copy()
                    p[1], p[12:14] = t, -30. * scale
                    p[indices] = initial * SCALE[indices]
                    p[3:10] = np.maximum(p[3:10], -8.)
                    if mode == "columns" and name == "smooth" and i == 0:
                        q = start["columns_smooth_" + str(t) + "_p"].copy()
                        q[12:14] = -30. * scale
                        np.testing.assert_allclose(model(q), start["columns_smooth_" + str(t) + "_y"],
                                                   rtol=0., atol=1.e-5)
                    trials.append(fit(experiment, model, p, free + indices, name=key,
                                      bounds=(low, high), maxiter=150))
                sol = min((a for a in trials if a.status > 0), key=lambda a: a.cost)
                abund = 10.**(sol.p[12:14] / scale)
                assert sum(10.**sol.p[3:10]) + sum(abund) < .75
                sol.pack(values, key)
                values[key + "_spread"] = abs(trials[0].cost - trials[1].cost)
                results[key] = sol
                values[tag + "_best"] = min((v for k, v in results.items() if k.startswith(tag + "_")),
                                            key=lambda v: v.cost).p
                info[key] = dict(cost=sol.cost, chi=experiment.costs(sol.y), df=experiment.df,
                                 SO=abund[0], PH3=abund[1], status=[int(v.status) for v in trials])
                np.savez(out.with_name("fits.npz"), **values)
                out.with_name("visits.json").write_text(json.dumps(info, indent=2))
        del model, xs
    out.write_text(json.dumps(dict(summary="Joint SO and PH3 sensitivity and a generous elemental scale. Exploratory.",
                                   metrics=output_metrics(results))))


if __name__ == "__main__":
    run()
