"""Cross the Sing and ExoSpecDB response and covariance on shared wavelength centers."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag
from scipy.sparse import vstack

from leakage import U, W, operators, solve
from observations import total
from passbands import arrays
from recovery import operators as averages
from shared_bands import BANDS
from width import experiment


def run(k):
    out = Path(os.environ["MCEG_RESULT"])
    g,_,public,_ = arrays()
    doc = U/("uShared"+k+"Fine")
    ref = json.loads((doc/"levels.json").read_text())
    with np.load(doc/"weights.npz") as a:
        ix = a["meansRight"]
        col = a["nativeRight"]
    c = total(g,"correlated")
    _,noise,_,r,left,_ = operators(k,"native",columns=col)
    _,second,_,s,other,right = operators(k,"sing")
    np.testing.assert_array_equal(left,other)
    same = np.searchsorted(public["wave"][right],g["bwave"][ix])
    np.testing.assert_array_equal(public["wave"][right[same]],g["bwave"][ix])
    assert len(same)==len(set(same))==245
    n = len(left)
    cam,det = r[:n],r[n:]
    cc,cg = noise[:n,:n],noise[n:,n:]
    actual = np.flatnonzero(g["use"])[col]
    assert np.allclose(c[np.ix_(actual,actual)],cg)
    results = {}

    def evaluate(key,a,cov,control=None):
        matrix = vstack((cam,a),format="csr")
        gram = (matrix@matrix.T).toarray()
        x = matrix@W- (3.30 if k=="F322W2" else 4.435)
        j = np.arange(len(x))<n
        target = np.column_stack((j,~j,j*x,(~j)*x))
        results[key] = {}
        for lo,hi in BANDS[k]:
            step = matrix@((W>=lo)&(W<=hi)).astype(float)
            design = np.c_[target,j*step,(~j)*step]
            given = np.zeros(len(x)),block_diag(cc,cov),design,matrix,left,np.arange(a.shape[0])
            u = solve(k,key,{},[1000],iterations=16000,given=given,product=gram)["results"][1000]
            w = 3*u["sd"]+u["bias"]
            label = f"{lo:g}/1000"
            if control:
                v = ref[control+"/"+label]
                np.testing.assert_allclose(w,3*v["sd"]+v["bias"],rtol=0.,atol=.005)
            if key.startswith(("width","mean","weighted")):
                v = ref["native/"+label]
                assert w>=3*v["sd"]+v["bias"]-v["dual_gap"]-.005
            results[key][f"{lo:g}"] = [a.shape[0],w,u["bias"],u["sd"],u["dual_gap"]]
        out.with_name("bounds.json").write_text(json.dumps(results,allow_nan=False))

    bins = averages(g,c)
    mean = bins["published_edges"]
    b = mean.project[ix][:,actual]
    np.testing.assert_allclose(np.asarray(b.sum(1)),1.)
    evaluate("means",b@det,mean.cov[np.ix_(ix,ix)],"means")
    evaluate("SingFull",s[n:],second[n:,n:],"sing")
    responses = [b@det,s[n:][same]]
    cov = [mean.cov[np.ix_(ix,ix)],second[n:,n:][np.ix_(same,same)]]
    for part,mask in [("All",np.ones(len(ix),bool)),("Full",g["coverage"][ix]>=.99)]:
        for i in range(2):
            for j in range(2):
                evaluate(f"response{i}cov{j}{part}",responses[i][mask],cov[j][np.ix_(mask,mask)])
    def grouped(tag,op):
        np.testing.assert_allclose(np.asarray(op.sum(1)),1.)
        assert np.asarray(op.sum(0)).min()>0
        evaluate(tag,op@det,op@cg@op.T)
    grouped("weighted",bins["weighted"].project[ix][:,actual])
    used = np.zeros_like(g["use"])
    used[actual] = True
    for size in (2,3,5,7):
        for phase in range(size):
            q = experiment(dict(g,use=used),c,size,phase)
            grouped(f"width{size}_{phase}",q.project[:,actual])
    out.write_text(json.dumps(dict(summary="Response sensitivity for "+k+". Counts, three standard errors plus bias, bias, standard errors and dual gap. No measured contrast.")))


if __name__=="__main__":
    run(sys.argv[1])
