"""Assess a sampling proposal. All physical odds require the reference grid."""
import json
import os
from pathlib import Path
import time

import numpy as np

from marginal import Atmosphere, LABELS, TEMPS, likelihood, free, prior
from passbands import U
from storage import archive


def run():
    out = Path(os.environ["MCEG_RESULT"])
    start = time.monotonic()
    model = Atmosphere("Guide")
    dense = likelihood(96)
    terms = likelihood(96,svd=True)
    rows = list(archive())
    spectra = {}
    for t in TEMPS:
        model.load(t)
        for key,p,ref in rows:
            if p[1]==t:
                spectra[key] = np.asarray(model(p))
        print("Loaded",t,round(time.monotonic()-start,1),flush=True)
    # A fixed numerical displacement at each temperature from one family.
    # The test spectra at that temperature can have different gases and sampling.
    anchors = {int(p[1]):ref-spectra[key] for key,p,ref in rows
               if "/polyCS2+loss285_" in key}
    bias = np.stack([anchors[min(anchors,key=lambda x:abs(t-x))] for t in TEMPS])
    results = {}
    for key,p,ref in rows:
        y = spectra[key]
        d = bias[TEMPS.index(p[1])]
        base = np.asarray(dense(ref))
        check = float(np.max(abs(np.asarray(terms(ref))-base)))
        assert check < 1.e-7
        results[key] = dict(bare=(np.asarray(terms(y))-base).tolist(),
                  corrected=(np.asarray(terms(y+d))-base).tolist(),
                  max_ppm=abs(y+d-ref).max(),svd=check)
    for name in ("bare","corrected"):
        v = np.stack([r[name] for r in results.values()])
        print(name,np.quantile(abs(v),[.5,.9,.99,1.]),flush=True)
    rng = np.random.default_rng(1183)
    begin = time.monotonic()
    for u in rng.random((400,len(free("gas")))):
        p = prior(u,"gas")
        v = np.asarray(terms(model(p)+bias[TEMPS.index(p[1])]))
        assert np.isfinite(v).all()
    ms = 2.5*(time.monotonic()-begin)
    print("ms",ms,flush=True)
    np.save(out.with_name("bias.npy"),bias)
    check = dict(labels=LABELS,temps=TEMPS,anchors=sorted(anchors),ms=ms,records=results)
    out.with_name("test.json").write_text(json.dumps(check))
    out.write_text(json.dumps(dict(summary="Compared the cheaper sampling grid with reference predictions. The displacement is used only to guide sampling.")))


if __name__=="__main__":
    run()
