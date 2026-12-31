"""Assess a fourth integration at the original cutoff, without release authority."""
import numpy as np

from power import accumulate, contrast
from trial import WORK, OUT, read, save, digest


def changes(prefix, initial, cutoff):
    ledger = read(WORK/"pairs1/pairs.json")["ledger"]
    src = WORK/initial
    meta = read(src/"power.json")
    with np.load(src/"scores.npz") as f:
        before = f["delta"]
    joint = None
    for i,seed in enumerate([*meta["seeds"],810514],1):
        root = WORK/(prefix+str(i))
        d = read(root/"result.json")
        path = root/"statistics.npy"
        if d["seed"]!=seed or d["ledger"]!=ledger or d.get("method","mc")!=meta["method"]:
            raise ValueError("Unpaired diagnostic")
        if digest(path)!=d["sha256"] or d["pairs_sha256"]!=digest(WORK/"pairs1/pairs.json"):
            raise ValueError("Changed diagnostic data")
        raw = np.load(path)
        if i==4:
            np.testing.assert_allclose(contrast(joint),before,rtol=0.,atol=1.e-9)
        joint = accumulate(joint,raw)
    after = contrast(joint)
    fourth = contrast(raw)
    ess = np.exp(2.*joint[...,0]-joint[...,1])
    peak = np.exp(joint[...,2]-joint[...,0])
    good = ((ess[2:,0].min(0)>=500.) & (ess[2:,1].min(0)>=100.) &
            (peak[2:].max(axis=(0,1))<=.05))
    checks = {}
    for row in ledger:
        if row["phase"]!="verification":
            continue
        s = slice(row["start"],row["end"])
        d = before[s]
        p = d[:,1]
        q = after[s,1]
        checks[row["case"]] = dict(
            original_paired=np.quantile(d[:,1]-d[:,0],[.05,.5,.95]).tolist(),
            original_positive=float(np.mean(p>0.)),
            before_hits=int(np.sum(p>cutoff)), after_hits=int(np.sum(q>cutoff)),
            different_hits=int(np.sum((p>cutoff)!=(q>cutoff))),
            fourth_hits=int(np.sum(fourth[s,1]>cutoff)),
            fourth_vs_original95=float(np.quantile(abs(fourth[s,1]-p),.95)),
            pooled_vs_original95=float(np.quantile(abs(q-p),.95)),
            pooled_supported=float(np.mean(good[s])))
    return checks


if __name__=="__main__":
    original = read(WORK/"testPower1/power.json")
    if original["tests"]["replication"] or original["passed"]:
        raise ValueError("Use only after failed numerical replication")
    bank = read(WORK/"support4/support.json")
    if bank["seed"]!=810514 or bank["calls"]>2000000:
        raise ValueError("Outside the registered budget")
    cutoff = original["threshold"]
    save(OUT/"precision.json",dict(
        scope="Post-test diagnostic only. Keep the original comparison and release decision.",
        threshold=cutoff, calls=bank["calls"], points=bank["count"], seed=bank["seed"],
        mc=changes("power","testPower1",cutoff), gl6=changes("quad","testQuad1",cutoff)))
