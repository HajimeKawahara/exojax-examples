"""Constrain a differential slope with an otherwise unknown common spectrum."""
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.sparse import csr_matrix, vstack
from scipy.stats import norm

from passbands import U, Sample, layout
from trial import digest

METHOD = U/"depot/methods/bounded_bias"
assert digest(METHOD/"bias.py")=="8fe0a90041e330555e7615cf14fe8fbe385b86ca4bdab6a84d75bdb50ab94f51"
sys.path.insert(0,str(METHOD))
from bias import adjust

BOOK = json.loads((U/"uIP/ip.json").read_text())
GRID = json.loads((U/"uMidGrid/grid.json").read_text())
W = 1.e4/np.geomspace(*GRID["limits"],BOOK["nx"])


@lru_cache
def rows(k):
    folder = Path(BOOK["folder"])
    assert folder.parent==Path("/dev/shm") and folder.name.startswith("wasp107-u-ip-")
    file = folder/("mid"+k+".npz")
    assert digest(file)==BOOK["files"]["mid"][k]
    with np.load(file) as d:
        base,p = d["start"],d["weights"]
        local = np.searchsorted(layout()[0][k],d["ix"])
    ix = base[:,None]+np.arange(p.shape[1],dtype=np.int32)
    response = csr_matrix((p.ravel(),ix.ravel(),np.arange(len(base)+1)*p.shape[1]),
                          shape=(len(base),len(W)))
    return local,response


def operators(k,mode,variant="",columns=None):
    obs = Sample(mode=mode,camera=variant,subset=(k,"G395H"))
    x,y = obs.obs.values()
    short = k=="F322W2"
    a,b = (2.90,3.70) if short else (3.90,4.97)
    left = np.flatnonzero((x.wave>a)&(x.wave<b))
    right = np.flatnonzero((y.wave>a-.035)&(y.wave<b+.035)&(y.d!=short))
    if columns is not None:
        assert mode=="native"
        right = columns
    source,m = rows(k+variant if variant=="tshirt" else k)
    selected = np.searchsorted(source,left)
    np.testing.assert_array_equal(source[selected],left)
    _,s = rows("Sing" if mode=="sing" else "G395H")
    s = s[y.mask] if y.project is None else y.project@s
    r = vstack((m[selected],s[right]),format="csr")
    np.testing.assert_allclose(r@np.ones(len(W)),1.,atol=3.e-12,rtol=0.)
    cov = block_diag(x.cov[np.ix_(left,left)],y.cov[np.ix_(right,right)])
    data = np.r_[x.data[left],y.data[right]]
    h = r@W-.5*(a+b)
    j = np.arange(len(h))<len(left)
    target = np.column_stack([j,~j,j*h,(~j)*h])
    return data,cov,target,r,left,right


def solve(k,mode,archive,radii,variant="",z=3.,iterations=2000,given=None,product=None):
    y,c,x,r,left,right = operators(k,mode,variant) if given is None else given
    index = np.arange(r.indices.min(),r.indices.max()+1)
    l = np.linalg.cholesky(c)
    white = lambda v:solve_triangular(l,v,lower=True)
    # The economy square root preserves the worst bias over an RMS ball.
    if product is None:
        product = (r@r.T).toarray()
    gram = white(white(product).T)*len(index)
    e,v = np.linalg.eigh(.5*(gram+gram.T))
    assert e.min()>-1.e-10*e.max()
    b = v*np.sqrt(np.maximum(e,0.))
    a = white(x)
    # The last two columns are the feature to difference.
    f = np.r_[np.zeros(x.shape[1]-2),1.,-1.]
    w = a@np.linalg.solve(a.T@a,f)
    d = b-a@np.linalg.lstsq(a,b,rcond=None)[0]
    key = k+mode+variant
    archive[key+"_left"],archive[key+"_right"] = left,right
    out = dict(n=[len(left),len(right)],lo=W[index[-1]],hi=W[index[0]],z=z,results={})
    for radius in radii:
        opt = adjust((w@b)[None],d.T@d,w@w,radius,z,tol=.001,maxiter=iterations)
        u = w-d@opt["correction"]
        h = solve_triangular(l.T,u)
        np.testing.assert_allclose(h@x,f,atol=1.e-7)
        residual = r.T@h
        unit_rms = np.sqrt(len(index))*np.linalg.norm(residual)
        unit_box = abs(residual).sum()
        sd = np.sqrt(h@c@h)
        np.testing.assert_allclose([sd,radius*unit_rms],[opt["error"],opt["bias"]],rtol=1.e-5,atol=.002)
        assert unit_box<=unit_rms+1.e-12
        slope = h@y
        gap = abs(slope)-z*sd
        row = dict(slope=slope,sd=sd,bias=unit_rms*radius,box=unit_box*radius,
                 rms_per_ppm=unit_rms,box_per_ppm=unit_box,
                 required_rms=max(gap,0.)/unit_rms,required_box=max(gap,0.)/unit_box,
                 tail=2*norm.sf(max(0.,abs(slope)-unit_rms*radius)/sd),
                 dual_gap=opt["upper"]-opt["lower"],steps=opt["iterations"])
        out["results"][radius] = row
        archive[key+f"_{radius}"] = h
        print(key,radius,np.round([slope,sd,row["bias"],row["box"],row["dual_gap"]],3),flush=True)
    return out


def main(modes="sing,means,native",cameras="F322W2,F444W",radii="250,1000",variants="primary",steps="2000"):
    out = Path(os.environ["MCEG_RESULT"])
    archive,book = {},{}
    for k in cameras.split(","):
        for mode in modes.split(","):
            for v in variants.split(","):
                tag = "" if v=="primary" else v
                book[k+mode+tag] = solve(k,mode,archive,list(map(int,radii.split(","))),
                                         tag,iterations=int(steps))
                out.with_name("leakage.json").write_text(json.dumps(book,indent=1))
    np.savez(out.with_name("weights.npz"),**archive)
    out.write_text(json.dumps(dict(summary="Slope contrasts orthogonal to levels with an explicit bound on common spectral leakage. Fixed instrumental responses and noise.")))


if __name__=="__main__":
    main(*sys.argv[1:])
