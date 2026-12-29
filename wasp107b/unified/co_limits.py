"""Find individual CO pairs that rule out shorter observing programs."""
import json
import os
from pathlib import Path
import sys

import numpy as np
from orthramp import factorize
from scipy.stats import norm

from co_resolved import read, TEMPS, variants, view
from hulls import separate


def run(table):
    dest = Path(os.environ["MCEG_RESULT"])
    ops = {}
    for tag in ("native","means"):
        _,v,x = view(tag,"Mix-full")
        ops[tag] = v,factorize(x,cholesky=v.L)

    def apply(tag,y):
        v,op = ops[tag]
        return op.apply(v.observe(y))

    def counts(delta):
        d = {k:np.linalg.norm(apply(k,delta)) for k in ops}
        assert d["native"]>=d["means"]-1.e-7>0.
        a = norm.isf(.01)+norm.ppf(.81)
        return d,{k:int(np.ceil((a/t)**2)) for k,t in d.items()}

    def check(tag,ref):
        keys = ref["pair"]
        n,q = len(TEMPS),TEMPS.index(4400)
        best,option = np.inf,None
        for name,(y,star,*b) in variants("means",keys,table):
            # Make both spectra before masking. At fixed disk each chord is linear.
            light = b[0] if b else y[:,:,None]*star[:,None,:]
            block = .95*y[:,:,None]+.05*light
            disk = .95+.05*star
            if name=="base-channel":
                d,visits = counts(y[:,0]-y[:,1])
                np.testing.assert_allclose(d[tag],ref["closest"],atol=1.e-7,rtol=0.)
                assert visits[tag]==ref["necessary"]
            np.testing.assert_allclose(block[:,:,q],y,atol=1.e-6,rtol=0.)
            for i,t in enumerate(TEMPS):
                v = block.reshape(len(y),2*n)/disk[:,[i]]
                m = apply(tag,v-v[:,[0]])
                r = np.linalg.qr(m,mode="r")
                sol = separate(r[:,:n],r[:,n:],np.eye(2*n),tol=1.e-6)
                if sol.upper>=best:
                    continue
                a,beta = sol.mixture_a,sol.mixture_b
                assert min(a.min(),beta.min())>=0.
                np.testing.assert_allclose([a.sum(),beta.sum()],1.,atol=1.e-9,rtol=0.)
                delta = v[:,:n]@a-v[:,n:]@beta
                d,visits = counts(delta)
                np.testing.assert_allclose(d[tag],sol.upper,atol=1.e-7,rtol=0.)
                best = sol.upper
                option = dict(pair=keys,response=name,disk=t,chords=[a,beta],temperature=TEMPS,
                              distance=d,necessary=visits,quiet=ref["necessary"])
        assert best<=ref["closest"]+1.e-7
        return option

    result = {}
    for tag in ops:
        pairs = read("uCOFamily","plans")[tag+"/admit"]["pairs"]
        last = read("uCOStars","plans")[tag+"/ordinary64"]["quiet"]
        for key,ref in [*pairs.items(),("ordinary64",last)]:
            row = check(tag,ref)
            result[tag+"/"+key] = row
            print(tag,key,row["response"],row["disk"],row["necessary"],flush=True)
    dest.with_name("limits.json").write_text(json.dumps(result,default=lambda x:x.tolist(),allow_nan=False))
    dest.write_text(json.dumps(dict(summary="Lower bounds from achievable pair distances at fixed disk. Test each individual pair on both matched samplings. No averaging of planets.")))


if __name__=="__main__":
    run(*sys.argv[1:])
