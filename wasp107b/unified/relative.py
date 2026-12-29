"""Use one camera overlap to predict the other under contamination of G395H."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from overlap import compare
from passbands import U,layout,Sample


def run(job="",family=""):
    dest = Path(os.environ["MCEG_RESULT"])
    star = dict(np.load(U/"uIP/stellar.npz"))
    groups,wave = layout()
    base = np.full(len(wave),20500.)
    if job:
        with np.load(U/job/"fits.npz") as f:
            base = f[str(f[family+"_best"])+"_y"]
    cameras = ("F322W2","F444W")
    cases = {}
    for location in ("G395H","camera"):
        models = {"quiet":base}
        active = np.isin(np.arange(len(wave)),np.concatenate(
                    [groups[k] for k in (("G395H","Sing") if location=="G395H" else cameras)]))
        for t,ratio in zip(star["temp"],star["ratios"].T):
            if t==4400:
                continue
            for step in range(-40,41):
                f = step/200.
                models[f"{t}_{step}"] = base*np.where(active,(1.-min(f,0.)*(ratio-1.))/(1.+max(f,0.)*(ratio-1.)),1.)
        for mode in ("all","sing"):
            obs = Sample(mode=mode,omit={"F322W2":[(0.,2.90),(3.70,6.)],"F444W":[(4.97,6.)]})
            tests = {k:compare(obs,k,"G395H",models) for k in cameras}
            def score(k,m):
                r = tests[k][m]
                return dict(model=m,offset=r["level"],q=r["q"],p=chi2.sf(r["q"],r["df"]),
                            slope=r["slope_ppm_um"],slope_sd=r["slope_sd"])
            for k,other in (cameras,cameras[::-1]):
                row = dict(quiet=score(k,"quiet"),linear_q=tests[k]["quiet"]["slope_q"],n=tests[k]["n"])
                for limit in (6,10,20,40):
                    choices = [m for m in models if m!="quiet" and abs(int(m.split("_")[1]))<=limit]
                    pick = min(choices,key=lambda m:tests[k][m]["q"])
                    row[str(limit/200.)] = dict(fit=score(k,pick),transfer=score(other,pick))
                    if limit==40:
                        row["by_temperature"] = {
                            str(t):score(k,min([m for m in choices if m.startswith(str(t))],key=lambda m:tests[k][m]["q"]))
                            for t in star["temp"] if t!=4400}
                print(mode,location,k,row["0.2"]["fit"],flush=True)
                cases[mode+"_"+location+"_"+k] = row
    dest.with_name("transfer.json").write_text(json.dumps(cases,indent=1))
    dest.write_text(json.dumps(dict(summary="Cross-arm transfer of one signed PHOENIX component. Positive steps are excess disk coverage in units of 0.005. Only relative levels are refitted.")))


if __name__=="__main__":
    run(*sys.argv[1:])
