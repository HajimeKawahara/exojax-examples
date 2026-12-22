"""Use one spectrum through a window at the edge of two orders."""

import sys

import numpy as np

C = 299792.458


def join(name,red,blue,site,c):
    a,b = [dict(np.load(f"data/{tag}_{c}.npz")) for tag in (red,blue)]
    x,y = [d.pop("grid")-C*np.log(site) for d in (a,b)]
    assert x[0]<-300. and y[-1]>75.
    # Use the redder order throughout the test window and adjust the
    # other order's normalization with the model overlap alone.
    v = np.r_[y[y<-220.],x[x>=-220.]]
    u = np.clip((v+300.)/160.,0.,1.)
    def match(k,d,grid):
        return np.interp(v,grid,d[k]) if k in d else 0.
    inside = (v>=-300.)&(v<=-140.)
    scale = np.median((match("flux",a,x)/match("flux",b,y))[inside])
    out = dict(grid=v+C*np.log(site))
    for k in sorted(a):
        if not k.startswith("blend_"):
            out[k] = u*match(k,a,x)+(1.-u)*scale*match(k,b,y)
    for label,d,grid,w in [("r",a,x,u),("b",b,y,(1-u)*scale)]:
        for k in d:
            if k.startswith("blend_"):
                out[k+label] = w*match(k,d,grid)
    assert np.all(np.diff(v)>0.) and np.isfinite(list(out.values())).all()
    keep = abs(v)<110.
    np.testing.assert_allclose(out["flux"][keep],match("flux",a,x)[keep])
    np.savez_compressed(f"{name}_{c}.npz",**out)
    print(c,scale,len(out),np.std((match("flux",a,x)-scale*match("flux",b,y))[inside]))


if __name__=="__main__":
    name,red,blue,site = sys.argv[1:]
    for c in "AB":
        join(name,red,blue,float(site),c)
