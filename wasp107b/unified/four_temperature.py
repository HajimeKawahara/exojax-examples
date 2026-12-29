"""Repeat the camera coincidence check on every archived four-gas fit."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from coincidence import conditional, evaluate, simulate, tests, U


def run(job,baseline,points):
    out = Path(os.environ["MCEG_RESULT"])
    obs,_ = conditional()
    previous = json.loads((U/baseline/"overlap.json").read_text())
    data = json.loads((U/points/"points.json").read_text())
    rows = {k:dict(line=r["line"]["joint"],fixed=r["fixed"]["ok"],
                   base=r["line"]["ok"] and r["fixed"]["ok"]) for k,r in data.items()}
    with np.load(U/job/"fits.npz") as fits:
        for tag,old in previous.items():
            law = next(t for t in ("Three","EqualHalf") if tag.startswith(t))
            f = tests(obs,law,tag[len(law):])
            assert len(f["locations"])==old["n"]
            sim = simulate(f,old["seed"],old["repeats"])
            for name,v in old["models"].items():
                y = fits[name.split("/")[1]+"_y"]
                trial = evaluate(f,obs,sim,y)
                for k in ("both","sum"):
                    for t in ("stat","tail"):
                        np.testing.assert_allclose(trial[k]["maximum"][t],
                            v[k]["maximum"][t],atol=1.e-9,rtol=0.)
            if tag==law:
                sim = simulate(f,old["seed"],600000)
            for name,row in rows.items():
                if data[name]["law"]!=law:
                    continue
                y = fits[name.split("/")[1]+"_y"]
                test = evaluate(f,obs,sim,y)
                row[tag] = {k:test[k]["maximum"] for k in ("both","sum")}
                if tag==law:
                    row["passes"] = bool(row["base"] and min(x["tail"] for x in row[tag].values())>.05)
            print(tag,sim.shape,flush=True)
    assert all("passes" in r for r in rows.values())
    out.with_name("rows.json").write_text(json.dumps(rows,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Check all archived temperatures for absolute adequacy at fixed spectra. The camera statistic uses absolute values.")))


if __name__=="__main__":
    run(*sys.argv[1:])
