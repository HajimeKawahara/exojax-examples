"""Check compression of the conditional line measurements at fixed spectra."""
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

from detail import conditional, layout, U
from orthogonal import clean
from methods.residual_modes.residual_modes import residual_modes


def train(obs, op, ix):
    _, w, c, _, _ = clean(obs, op)
    design = op.T @ (obs.cov @ w[:8].T)
    np.testing.assert_allclose(design.T @ design, c[:8,:8], atol=1e-8)
    np.testing.assert_allclose(design.T @ op.T, w[:8], atol=1e-9)
    signals = []
    for law in ("Mix", "Transfer"):
        with np.load(U/("uNoG"+law)/"fits.npz") as f:
            for t in (410,450,480,510,545,580,630):
                def model(tag):
                    return f[f"noise{law}-omitG395H{tag}_{t}_y"][ix]
                base = "CS2+loss285+limited"
                reference = model(base)
                for tag in (base+"+noCH4",base+"+noCO","plain+loss285+limited",base+"+fixATMO"):
                    signals.append(model(tag)-reference)
    field = op.T @ np.column_stack(signals)
    root = field / np.linalg.norm(field,axis=0) / np.sqrt(56)
    modes, variance = residual_modes(design,root)
    q = np.column_stack((np.linalg.qr(design)[0],modes))
    np.testing.assert_allclose(q.T @ q,np.eye(q.shape[1]),atol=1e-9)
    np.testing.assert_allclose(q @ (q.T @ root),root,atol=1e-10)
    np.testing.assert_allclose(((modes.T @ root)**2).sum(1),variance,rtol=1e-6,atol=1e-15)
    np.testing.assert_allclose(np.sum((q[:,:8].T @ root)**2)+variance.sum(),1.)
    return q,variance


def pairs(ix,grids):
    ref = json.loads((U/"uMajorDetail/partition.json").read_text())
    def cost(j,tag):
        return ref["extra"]["q"][ref["names"].index(j+"/"+tag)]
    with np.load(U/"uMajorThree/fits.npz") as f, np.load(U/"uNHMatched/fits.npz") as h:
        for view,label in (("-means","means"),("","columns")):
            start = "noiseThree"+view+"front"
            tag = start+"CS@30"
            a = h[str(h[tag+"_best"])+"_y"][ix]
            for gas in ("H2O","CO2","SO2","CO","CS2","grey"):
                change = {"CS2":"","grey":"CS+grey"}.get(gas,"CS+no"+gas)
                alt = start+change+"@30"
                expected = cost("uMajorThree",alt)-cost("uNHMatched",tag)
                yield label,gas,a,f[str(f[alt+"_best"])+"_y"][ix],expected
    start = "noiseMIRIFlat-full"
    upper = "CO-upper-4-30~"
    deep = "CS2-deep-4-300@"
    with np.load(U/"uFloorSing/fits.npz") as f:
        for co in ("",upper):
            tag = start+co+deep
            for amount in ("ATMO","NEMESIS"):
                yield "published",co+amount,f[tag+"off_520_y"][ix],f[tag+amount+"_520_y"][ix],None
    for grid in grids:
        with np.load(U/grid/"forecasts.npz") as f:
            for job,co in (("uMiriInside",""),("uFloorTransfer",upper)):
                g = job+"/"+start
                yield grid,job,f[g+deep+"30_520"][ix],f[g+co+deep+"0_520"][ix],None


def run(action,*grids):
    out = Path(os.environ["MCEG_RESULT"])
    obs,op = conditional()
    ix = layout()[0]["G395H"][obs.mask]
    if action=="basis":
        q,v = train(obs,op,ix)
        np.savez(out.with_name("basis.npz"),q=q,variance=v)
        print(q.shape,1.-v.sum())
        out.write_text(json.dumps(dict(summary="Freeze eight gas directions and residual modes of 56 four-visit forecast differences.")))
        return
    assert action=="score"
    with np.load(U/"uModeBasis/basis.npz") as f:
        q,v = f["q"],f["variance"]
    rows = []
    for view,gas,a,b,expected in pairs(ix,grids):
        z = op.T @ (obs.data[:,None]-np.stack([a,b],axis=1))
        d2 = np.sum((z[:,1]-z[:,0])**2)
        delta = np.diff(np.sum(z*z,axis=0)).item()
        if expected is not None:
            np.testing.assert_allclose(delta,expected,atol=1e-6,rtol=0.)
        for k in sorted({0,1,2,4,8,16,len(v)}):
            while 0<k<len(v) and np.isclose(v[k],v[k-1],rtol=1e-8,atol=0.):
                k+=1
            h = q[:,:8+k].T @ z
            retained = np.sum((h[:,1]-h[:,0])**2)/d2
            value = np.diff(np.sum(h*h,axis=0)).item()
            assert 0<=retained<=1.00000001 and d2>0.
            ok = retained>=.9 and abs(value-delta)<1 and (abs(delta)<=1 or value*delta>0)
            rows.append(dict(view=view,contrast=gas,extra=k,training=1.-v[k:].sum(),d2=d2,
                             retained=retained,delta=delta,projected=value,meets=ok))
    with out.with_name("modes.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    out.write_text(json.dumps(dict(summary="Within-bin squared separation and signed residual cost at fixed predictions. No changes to the decision.")))


if __name__=="__main__":
    run(*sys.argv[1:])
