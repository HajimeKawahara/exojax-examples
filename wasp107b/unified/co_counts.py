"""Check simultaneous CO classification risk across the three specified profiles."""
import json
import os
from pathlib import Path
import sys

import numpy as np

from trial import digest

U = Path("work/unified")
sys.path.insert(0,str(U/"depot"))
assert digest(U/"depot/methods/pairwise_decision/wins.py")=="93d48e52ec32d3904fb005712fb8cfa6092bee52d0ff3cadbde0d8e50c5717f8"
from methods.pairwise_decision.wins import calibrate


def run():
    out = Path(os.environ["MCEG_RESULT"])
    def load(job):
        return json.loads((U/job/"plans.json").read_text())
    classes = ["low","high","uniform"]
    result = {}
    for tag,ref in load("uCOChoice").items():
        rows = [ref["direct"]]+[load("uChord"+k)[tag]["union"] for k in ("Top","Bottom")]
        a,b = np.array([(r["min_A"],r["max_B"]) for r in rows]).T
        common = ref["independent"]
        order = [2,0,1]
        check = calibrate(3,a,b,1./np.sqrt(common["visits"]))
        for x,k in zip(check[:2],("win_A","win_B")):
            np.testing.assert_allclose(x,np.array(common[k])[order],atol=1.e-10)
        for x,k in zip(check[2:],("power","size")):
            np.testing.assert_allclose(x,[common["tests"][s][k] for s in classes],atol=1.e-10)
        cases = {}
        for scale in (1.,.5):
            mean,half = (a+b)/2,scale*(a-b)/2
            for rho in (0.,.01,.05):
                def rule(n):
                    return calibrate(3,mean+half,mean-half,np.sqrt(rho+(1.-rho)/n))
                case = dict(visits=None)
                if rho:
                    case.update(limit=rule(np.inf).power.tolist())
                if not rho or min(case["limit"])>.81:
                    n = 1
                    while min(rule(n).power)<.81:
                        n += 1
                    r = rule(n)
                    case.update(visits=n,power=r.power.tolist(),error=r.error.tolist(),
                                below=rule(n-1).power.tolist(),first=r.first.tolist(),second=r.second.tolist())
                cases[f"{scale}/{rho}"] = case
                print(tag,scale,rho,case["visits"],case.get("power",case.get("limit")),flush=True)
        result[tag] = dict(cases=cases,classes=classes,
                           observation=calibrate(3,a,b,1.).decide(np.array(ref["scores"])[order]))
    out.with_name("tests.json").write_text(json.dumps(result,allow_nan=False))
    out.write_text(json.dumps(dict(summary="Reproduced the original two-win thresholds. Compare summed failure probabilities with equal failure allocations using the same Gaussian bounds.")))


if __name__=="__main__":
    run()
