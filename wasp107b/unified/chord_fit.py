"""Change the illumination of the fitted planets at fixed parameters."""
import json
import os
from pathlib import Path

import numpy as np

from detail import conditional
from errors import selected
from full_pairs import square
from passbands import U, layout
from response_power import read
from solve import contamination


def run():
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    full = selected("Three-full")
    ix = layout()[0]["G395H"]
    m = ix[obs.mask]
    cases = read("uChordBank","cases")
    j,h = [cases["star"].index(t) for t in (4400,3400)]
    light = np.load(U/"uChordBank/light.npz")
    base = light["base"]
    changes,records,values = {},{},{}
    for i,k in enumerate(cases["labels"],1):
        reference = k in ("noiseThree-fullppb30_510","noiseThree-fulloff_510")
        job = "uWeakRetry" if reference else ("uDeckBasis" if k in read("uDeckBasis","scores") else "uCOPressure")
        p = np.asarray(read(job,"scores")[k]["p"])
        f = p[15]
        with np.load(U/job/"fits.npz") as data:
            old = data[k+"_y"]
        baseline = base[0,:,i,j]*contamination(p,3400)[ix]
        np.testing.assert_allclose(baseline,old[ix],atol=1.e-5,rtol=0.)
        changes[k] = {}
        for tag,a in zip(("inside","resolved"),base):
            y = old.copy()
            y[ix] = (a[:,i,j]-min(0.,f)*(a[:,i,h]-a[:,i,j]))/(1.+max(0.,f)*(a[:,0,h]-1.))
            delta = y-old
            info = dict(f=f,peak=np.max(abs(delta)),norm=np.linalg.norm(full.white(full.observe(delta))),
                        means=np.linalg.norm(op.bin_operator@delta[m]),detail=np.linalg.norm(op.T@delta[m]),
                        delta_q=square(full.residual(y))-square(full.residual(old)))
            changes[k][tag] = info
            if reference and tag=="resolved":
                records[job+"/"+k] = dict(law="Three",p=p.tolist(),**info)
                values[job+"/"+k] = y
    assert len(values)==2
    np.savez(out.with_name("forecasts.npz"),**values)
    out.with_name("errors.json").write_text(json.dumps(records))
    out.with_name("changes.json").write_text(json.dumps(changes))
    out.write_text(json.dumps(dict(summary="Hold the signed fitted cool fraction fixed. Integrate blocked light separately on both stellar grids.")))


if __name__=="__main__":
    run()
