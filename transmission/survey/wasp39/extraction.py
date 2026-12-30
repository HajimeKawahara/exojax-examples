"""Transfer frozen mean contrasts to other reductions of the same public G395H visit."""
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix

from detail import Detail
from measure import GASES, SCALE, bins, radius
from run import WORK
from score import read_forecast, table
from sensitivity import opened


def product(archive, limb, scale):
    pieces = []
    for i in (1,2):
        name = f"ZENODO/4_TRANSMISSION_SPECTRA/{limb}_LimbDarkening/NIRSpec_G395H_NRS{i}/{scale}.csv"
        with archive.open(name) as f:
            x = np.loadtxt(f,delimiter=",",skiprows=1,usecols=(1,2,3,4,5,6))
        pieces.append(np.column_stack((np.full(len(x),i-1),x)))
    det,w,lo,hi,r,a,b = np.vstack(pieces).T
    assert np.all(np.diff(w)>0.) and np.all((lo<w)&(w<hi)) and np.all(a+b>0.)
    return dict(det=det.astype(int),wG=w,lo=lo,hi=hi,dG=hi-lo,yG=radius(r),eG=SCALE*(a+b)/2.)


def match(source,target):
    w = source["wG"]
    use = (w>=target["lo"][:,None]) & (w<target["hi"][:,None])
    use &= source["det"]==target["det"][:,None]
    assert np.max(use.sum(0))==1
    coverage = (use@source["dG"])/target["dG"]
    keep = (coverage>=.8)&(coverage<=1.2)
    m = csr_matrix(use[keep]/source["eG"]**2)
    e = 1./np.sqrt(np.asarray(m.sum(1)).ravel())
    a = m.multiply(e[:,None]**2).tocsr()
    np.testing.assert_allclose(a.sum(1),1.,atol=1.e-12,rtol=0.)
    return keep,a,e


def compare(t, means, limb, scale, data, offsets, scores, source="Tada"):
    keep,a,err = match(t,data)
    det = data["det"][keep]
    x,y = a@t["yG"],data["yG"][keep]
    for i in (0,1):
        v = (y-x)[det==i]
        med = np.median(v)
        offsets.append((source,limb,scale,i+1,len(v),med,
                        1.4826*np.median(np.abs(v-med)),np.sqrt(np.mean((v-med)**2))))
    if scale=="R100":
        return
    # Use a common set of wavelengths and the same fixed forecasts in all three products.
    mu = (a@means.T).T
    for name,obs,sigma in ((source,x,err),(limb,y,data["eG"][keep]),(limb+"_common",y,err)):
        if limb=="Fixed" and name==source:
            continue
        j,b = bins(data["wG"][keep],sigma,det)
        d = Detail(dict(j=j,B=b,eG=sigma,eB=np.sqrt(b**2@sigma**2)))
        for gas,null in zip(GASES[:5],mu[1:]):
            diff = d(mu[0]-null)
            length = np.linalg.norm(diff)
            z = d(obs-null)@diff/length
            scores.append((name,scale,gas,len(obs),len(b),length,z,z*length-.5*length**2))


def evaluate(lock):
    out = Path(os.environ["W39_JOB"])
    _,t = opened()
    _,f = read_forecast(WORK/lock)
    offsets,scores,grids = [],[],{}
    with ZipFile(WORK/"carter.footer") as archive:
        for limb in ("Fit","Fixed"):
            for scale in ("bins_scale1","bins_scale2","bins_scale3","bins_scale4","bins_scale5","R100"):
                data = product(archive,limb,scale)
                if limb=="Fit":
                    grids[scale] = (data["wG"],data["lo"],data["hi"])
                else:
                    np.testing.assert_allclose((data["wG"],data["lo"],data["hi"]),grids[scale])
                compare(t,f["means"][:,1],limb,scale,data,offsets,scores)
            compare(product(archive,limb,"bins_scale1"),None,limb,"R100",data,offsets,scores,"scale1")
    table(out,"extraction.csv","source scale gas n bins distance measured fixed_log_ratio",scores)
    table(out,"offsets.csv","reference limb scale nrs n median_difference mad_sigma rms_centered",offsets)


if __name__=="__main__":
    evaluate(sys.argv[1])
