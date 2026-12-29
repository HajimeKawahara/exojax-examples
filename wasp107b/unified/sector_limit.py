"""Necessary area limits from the two fixed methane residuals."""
import json
import os
import sys
from pathlib import Path

import numpy as np


def run():
    out = Path(os.environ["MCEG_RESULT"])
    u = Path("work/unified")
    lines = json.loads((u/"uLineStar/ranges.json").read_text())
    rows = json.loads((u/"uPatchDense/cases.json").read_text())["rows"]
    spec = json.loads((u/"uFixedBulk/manifest.json").read_text())["CH4"]
    assert lines["names"]==spec["names"] and lines["values"]==spec["values"]
    assert lines["fields"][0]=="fitted_coverage" and lines["fields"][-1]=="upper_bound"
    assert lines["values"][-1]==-30.
    cases = {"fitted":None,"envelope":None}
    if sys.argv[1:]==["noise"]:
        noise = json.loads((u/"uLineNoise/noise.json").read_text())
        cases.update(noise["tests"])
        nominal = json.loads((u/"uSectorLimit/limits.json").read_text())["limits"]
    result = {}
    for v in lines["values"][:2]:
        assert [r[2] for r in rows if r[:2]==["CH4",v]]==spec["names"]
        limits = {}
        for case,model in cases.items():
            col = 0 if case=="fitted" else -1
            bounds = []
            for tag in lines["records"]["CH4"]:
                if col==0 and tag!="base":
                    continue
                cuts = []
                for name in ("CH4","CH4Only"):
                    r = lines["records"][name][tag]
                    a,b = [np.asarray(r[str(x)])[:,col] for x in (-30.,v)]
                    threshold = -lines["threshold"]
                    if model:
                        threshold = -model["threshold"]*model["sd"][noise["names"].index(name)]
                    assert np.all(a>b)
                    f = (a-threshold)/(a-b)
                    np.testing.assert_allclose((1.-f)*a+f*b,threshold,atol=1.e-12,rtol=0.)
                    cuts.append(f)
                bounds.append(np.min(cuts,axis=0))
            assert len(bounds)==(1 if col==0 else 9)
            limits[case] = np.max(bounds,axis=0).tolist()
            if model is None and len(cases)>2:
                np.testing.assert_array_equal(limits[case],nominal[str(v)][case])
            assert 0.<max(limits[case])<1.
            print(v,case,np.percentile(limits[case],[0,50,100]))
        assert np.all(np.array(limits["fitted"])<=limits["envelope"])
        result[str(v)] = limits
    out.with_name("limits.json").write_text(json.dumps(dict(names=spec["names"],limits=result)))
    out.write_text(json.dumps(dict(summary="Necessary methane-rich area limits on fixed backgrounds at the nominal eleven-line threshold.")))


if __name__=="__main__":
    run()
