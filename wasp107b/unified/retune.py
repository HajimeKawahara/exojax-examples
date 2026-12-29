"""Test the composite shared-spectrum hypothesis for each discrete calibration."""
import json
import os
from pathlib import Path
import numpy as np
import jax
from scipy.sparse import vstack

from detector import matrix
from grid import wavenumber_grid
from leakage import BOOK,GRID,W,operators,solve
from passbands import U,Sample,arrays
from stress_ip import planets,camera


def main():
    assert jax.default_backend()=="gpu" and jax.config.x64_enabled
    out = Path(os.environ["MCEG_RESULT"])
    nu = wavenumber_grid(*GRID["limits"],BOOK["nx"],xsmode="premodit")[0]
    dense = np.array([d for d,y in dict(planets(nu)).values()]).T.copy()
    g,_,pub,_ = arrays()
    old = dict(np.load(U/"uLeak/weights.npz"))
    report,archive = {},{}
    k = "F322W2"
    inputs = {mode:operators(k,mode) for mode in ("native","means","sing")}
    cams = {}
    left = inputs["native"][-2]
    for key,keep,m in camera(k,nu):
        cams[key] = m[np.searchsorted(np.flatnonzero(keep),left)]
    variants = ("base","quarter","outside","plus","minus","wide","narrow","smooth","red","blue")
    for public in (False,True):
        kw = dict(public=(pub["wave"],pub["width"]),order=16) if public else {}
        for calibration in variants:
            ip = matrix(nu,g,variant=calibration,**kw)
            for mode in (("sing",) if public else ("means","native")):
                y,c,target,nominal,j,right = inputs[mode]
                obs = Sample(mode=mode,subset=("G395H",)).obs["G395H"]
                s = (ip[obs.mask] if obs.project is None else obs.project@ip)[right]
                ss = (s@s.T).toarray()
                for change,m in cams.items():
                    tag = change+"_"+calibration
                    label = k+mode+tag
                    r = vstack((m,s),format="csr")
                    if tag=="nominal_base":
                        np.testing.assert_allclose((r-nominal).data,0.,atol=2.e-12,rtol=0.)
                    xx = target.copy()
                    xx[:,2:] = xx[:,:2]*((r@W)-3.30)[:,None]
                    ms = (m@s.T).toarray()
                    rr = np.block([[(m@m.T).toarray(),ms],[ms.T,ss]])
                    info = solve(k,mode,archive,[1000],tag,iterations=2400,
                                 given=(y,c,xx,r,j,right),product=rr)
                    record = info["results"][1000]
                    fixed = old[k+mode+"_1000"]
                    record["fixed_leakage"] = (fixed@(r@dense)).tolist()
                    record["new_leakage"] = (archive[label+"_1000"]@(r@dense)).tolist()
                    record["worst_z"] = (abs(record["slope"])-record["bias"])/record["sd"]
                    report.setdefault(mode,{})[tag] = record
                out.with_name("retune.json").write_text(json.dumps(report))
            del ip
    np.savez_compressed(out.with_name("weights.npz"),**archive)
    out.write_text(json.dumps(dict(summary="Composite null check. Each operator determines its own contrast before applying data. Report the least significant of the 70 checks for each view.")))


if __name__=="__main__":
    main()
