"""Use the same opacity changes at the rotation of each comparison object."""

import sys

import numpy as np

from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from methane_hybrid import water
from sulfide_pressure import opacity


def source(m,c):
    layer = {86:"depth86",90:"btDepth90",92:"btDepth92"}[m]
    t0 = {86:2.07405,90:1.98139,92:1.94519}[m]
    z = dict(np.load(f"data/{layer}_{c}_layers.npz"))
    ref = np.load(f"data/waterBand{m}_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    def render(delta):
        tau = z["opacity"]+delta
        assert tau.min()>-1.e-8
        intensity = np.asarray(art.run_intensity(tau.clip(0.),t))
        return np.stack([(2*art.mus*art.weights)@intensity,integrate(intensity,kernel)])[:,::-1]
    base = render(0.)
    norm = np.quantile(base,.8,axis=1)[:,None]
    np.testing.assert_allclose(base[1]/norm[1],ref["flux"],atol=1.e-9)
    def response(delta,key=None):
        f = (render(delta)-base)/norm
        if key:
            np.testing.assert_allclose(f[1],ref[key],atol=1.e-9)
        return f[0]
    far = water(z,np.array([t0]))
    gas = opacity(m,x,t,p,q[6]*z["units"])
    out = dict(grid=ref["grid"],flux=base[0]/norm[0],far=response(far,"far"),
               blend_ch4=response(-.5*z["ch4"]))
    for k in ("mixture","drop","inside"):
        change = gas[k]-gas["native"]
        out[k] = response(far+change,k)
        out["original_"+k] = response(change)
    out["none"] = response(far-gas["native"],"none")
    return out


if __name__=="__main__":
    name,index = sys.argv[1:]
    for c in "AB":
        d = source(int(index),c)
        np.savez_compressed(f"{name}{c}_{index}.npz",**d)
        print(index,c,max(abs(d["far"])),max(abs(d["mixture"]-d["drop"])),flush=True)
