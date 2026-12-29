"""A common-spectrum test after allowing independent stellar corrections."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.stats import chi2

from leakage import operators, solve
from passbands import U, arrays, layout
from trial import digest

assert digest(U/"depot/methods/corrected_contrast/correction.py")=="96bcc990ef03d10489099ab82567d2208a86300115f53d7d8087350311043a2b"
assert digest(U/"depot/methods/stellar_mixture/mixture.py")=="7c95360845c60701d9cee249ab148e8c6f55e4e55c73d5e3d91c753a7a9d0473"
sys.path.insert(0,str(U/"depot"))
from methods.corrected_contrast.correction import Corrected


def test(k,mode,radius,star):
    y,c,x,r,left,right = operators(k,mode)
    grid = layout()[0]
    g = arrays()[0]
    with np.load(U/"uLeak/weights.npz") as f:
        key = f"{k}{mode}_{radius}"
        if key in f:
            slope = f[key]
        else:
            archive = {}
            solve(k,mode,archive,[radius],given=(y,c,x,r,left,right))
            slope = archive[key]
    # Interchange level and slope targets to construct a second contrast.
    record = {}
    solve(k,mode,record,[radius],given=(y,c,x[:,[2,3,0,1]],r,left,right))
    level = record[f"{k}{mode}_{radius}"]
    pair = np.stack([slope,level])
    np.testing.assert_allclose(pair@x,[[0,0,1,-1],[1,-1,0,0]],atol=1.e-7)
    a = np.arange(144)*2*np.pi/144
    directions = np.column_stack([np.cos(a),np.sin(a)])/np.sqrt(np.diag(pair@c@pair.T))
    weights = directions@pair
    size = r.indices.max()-r.indices.min()+1
    op = r.T@pair.T
    bias = radius*np.sqrt(size*np.einsum("ij,jk,ik->i",directions,op.T@op,directions))
    s = star[grid["Sing" if mode=="sing" else "G395H"]]
    if mode=="native":
        s = s[g["use"]]
    if mode=="means":
        s = g["b"]@s
    ratios = np.vstack([star[grid[k][left]],s[right]])
    result = dict(measured=(pair@y).tolist(),covariance=(pair@c@pair.T).tolist(),fractions={})
    for f in (0.,.03,.05,.10,.20):
        ceiling,offset,var = [],[],[]
        for sel in (slice(len(left)),slice(len(left),None)):
            flux = 1.+f*(ratios[sel]-1.)
            visit = Corrected(y[sel],c[sel,sel],flux,flux)
            hi,leak,sd = np.array([visit.bound(h) for h in weights[:,sel]]).T
            ceiling.append(hi)
            offset.append(leak)
            var.append(sd**2)
        # For a fixed true correction, the noise lies in the two-dimensional
        # ellipse with probability 0.95. Its support in every tested direction
        # is at most the bound below, including directions selected from y.
        sd = np.sqrt(np.sum(var,0))
        gap = -np.sum(ceiling,0)-bias
        r95 = np.sqrt(chi2.ppf(.95,2))
        charge = np.sum(offset,0)
        lower = np.maximum(gap-r95*sd,0.)
        candidate = lower/(charge+1.e-9)
        j = candidate.argmax()
        bad = np.any((charge<1.e-8)&(lower>1.e-6))
        distances = {cap:max(0.,np.max((gap-charge*cap)/sd)) for cap in (0,100,150,300,500)}
        if not f:
            np.testing.assert_allclose(sd,np.sqrt(np.einsum("ij,ij->i",weights,weights@c)),rtol=1.e-9)
            np.testing.assert_allclose(gap,-weights@y-bias,atol=1.e-7)
        result["fractions"][f] = dict(distance=distances,
              lower_offset_95=None if bad else float(candidate[j]),infeasible_slope=bool(bad),
              direction=directions[j].tolist(),bias=bias[j],sd=sd[j],charge=charge[j])
        print(k,mode,f,round(distances[0],3),round(candidate[j],1),bad,flush=True)
    return result


def main(radius="1000"):
    out = Path(os.environ["MCEG_RESULT"])
    star = np.load(U/"uIP/stellar.npz")["ratios"]
    results = {}
    for k in ("F322W2","F444W"):
        for mode in ("native","means","sing"):
            results[k+mode] = test(k,mode,int(radius),star)
            out.with_name("corrected.json").write_text(json.dumps(results))
    out.write_text(json.dumps(dict(summary="Conservative two-coordinate exclusion for one overlap at fixed responses and channel flux mixing. Independent offsets before correction.")))


if __name__=="__main__":
    main(*sys.argv[1:])
