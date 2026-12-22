"""Keep strong hot lines and bin the remaining water opacity for sunspot tests."""

import sys

import numpy as np

from torch_water import BASE,catalogue,partition,strengths

TEMPS = (2700,3000,3300)


def deposit(x,nu,s):
    i = (nu-x[0])/(x[1]-x[0])
    lo = np.floor(i).astype(int)
    r = i-lo
    use = (lo>=0)&(lo<len(x)-1)
    return sum(np.bincount(lo[use]+j,weights=s[use]*w[use],minlength=len(x))
               for j,w in enumerate((1-r,r)))


def prepare(block):
    d = catalogue(block)
    # Recomputed level differences can cross the nominal file edges.
    x = block*100+np.arange(-2560,34561)/320.
    q = d.s3000>=2.e-25
    a = {k:d.loc[q,k].values for k in ("u","l","A")}
    z = d[~q]
    for temp in TEMPS:
        s = strengths(temp,z.A.values,z.g.values,z.nu.values,z.el.values,partition(BASE))
        grid = deposit(x,z.reference.values,s)
        inside = z.reference.between(x[0],x[-1],inclusive="left")
        np.testing.assert_allclose(grid.sum(),s[inside].sum(),rtol=1.e-10,atol=0.)
        print(temp,1-grid.sum()/s.sum(),flush=True)
        a[f"weak{temp}"] = grid
    print(block,len(d),q.sum(),z.s3000.sum()/d.s3000.sum(),flush=True)
    np.savez_compressed(f"spot{block}.npz",grid=x,**a)


if __name__=="__main__":
    prepare(int(sys.argv[1]))
