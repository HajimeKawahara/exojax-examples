"""Keep the primary gas estimates and separate diagnosed training sensitivities."""
import sys
import numpy as np

from atmosphere import GASES
from likelihood import ARMS
from trial import WORK, OUT, save, read, digest


def select(first,second,key):
    rows = {}
    for gas in GASES[:5]:
        a,b = first[key][gas],second[key][gas]
        rows[gas] = []
        for j in range(3):
            source = "reference" if a["usable"][j] else "supplement" if b["usable"][j] else None
            x = b if source=="supplement" else a
            rows[gas].append(dict(source=source,delta=x["delta"][j] if source else None,
                     logbf=x["logbf"][2*j:2*j+2] if source else None,
                     ess=min(x["ess"][2*j:2*j+2]),peak=max(x["peak"][2*j:2*j+2]),
                     spread=x["spread"][j]))
    return rows


def stellar_comparisons(priors):
    result = {}
    for key,cases in priors.items():
        rows = {}
        for gas in GASES[:5]:
            f,o=cases["all"],cases[gas]
            logbf=np.array(f["z"])-o["z"]
            runs=np.array(f["z_runs"])-o["z_runs"]
            spread=np.ptp(runs[:,1::2]-runs[:,::2],axis=0)
            ess=np.minimum(f["ess"],o["ess"])
            peak=np.maximum(f["peak"],o["peak"])
            ok=(ess>=500.)&(peak<=.05)
            rows[gas]=dict(logbf=logbf.tolist(),delta=(logbf[1::2]-logbf[::2]).tolist(),
                      ess=ess.tolist(),peak=peak.tolist(),spread=spread.tolist(),
                      usable=(ok[::2]&ok[1::2]&(spread<=.5)).tolist())
        result[key] = rows
    return result


def main(primary,supplement,stellar,targeted):
    raw = read(WORK/"gas1/gas.json")
    fit = read(WORK/"bands1/fit.json")
    if raw["full"] != fit["full"]:
        raise ValueError("Different primary integrals")
    paths = [WORK/name/"controls.json" for name in (primary,supplement)]
    original,extra = [read(p)["tests"] for p in paths]
    prior_paths = [WORK/name/"stellar.json" for name in (stellar,targeted)]
    prior,focused = [stellar_comparisons(read(p)["tests"]) for p in prior_paths]
    guide, displacement, change = {},{},{}
    for gas in GASES[:5]:
        item = raw["gas"][gas]
        for key in ("logbf","change"):
            np.testing.assert_allclose(original["nominal"][gas]["delta" if key=="change" else key],
                                       item[key],rtol=0.,atol=1.e-7)
        full = np.asarray(raw["full"]["guide_runs"])
        omit = np.asarray(item["omission"]["guide_runs"])
        guide[gas]=(np.logaddexp(*full)-np.logaddexp(*omit)).tolist()
        displacement[gas]=(np.asarray(extra["nominal"][gas]["delta"])-item["change"]).tolist()
        med = np.array([fit["posterior"][a][gas][1] for a in ARMS])
        change[gas]=(med[1::2]-med[::2]).tolist()
    variants = {k:select(original,extra,k) for k in original if k!="nominal"}
    variants.update({key:select(prior,focused,key) for key in prior})
    for key,rows in variants.items():
        print(key,[(r[1]["source"], round(r[1]["delta"],3) if r[1]["source"] else None)
                   for r in rows.values()])
    save(OUT/"summary.json",dict(arms=ARMS, controls=variants, guide_logbf=guide,
         abundance_median_shift=change, extra_nominal_minus_reference=displacement,
         control_hashes={str(p):digest(p) for p in paths+prior_paths}))


if __name__ == "__main__":
    main(*sys.argv[1:])
