"""Test H2S on the red side of 2.07405 against the coincident water line."""

from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

from catalog import BASE, C, water
from disk import integrate, rings
from exojax.database.exomol.api import MdbExomol
from exojax.opacity.lpf.api import OpaDirect
from exojax.rt.emis import ArtEmisPure
from opacity import xs
from sulfide_profiles import responses
from sulfur import depth


def compute(c):
    z = np.load(f"data/depth86_{c}_layers.npz")
    ref = np.load(f"data/grad86_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    kernel = rings(art.mus,art.weights,.75,z["spin"])
    opacity = z["opacity"]
    def emit(dx):
        tau = opacity+dx
        return integrate(np.asarray(art.run_intensity(tau.clip(0.),t)),kernel)[::-1]
    base = emit(0.)
    norm = np.quantile(base,.8)
    def change(dx):
        return (emit(dx)-base)/norm
    np.testing.assert_allclose(base/norm,ref["flux"],rtol=1.e-8,atol=1.e-9)
    out = {k:ref[k] for k in ["grid","flux","w24","no_ch4","no_nh3","no_co2","no_h2s"]}
    o = SimpleNamespace(m=86,grid=x,units=z["units"],bg=dict(temp=t,pressure=p),response=change)
    full = 1.e6*q[6]*depth(o,pd.DataFrame(dict(np.load("data/aytK.npz"))))
    np.testing.assert_allclose(change(-full),out["no_h2s"],rtol=1.e-7,atol=1.e-9)
    # Apply the independent HITRAN comparison to all five matched lines.
    record = dict(h2s=q[6]*1.e6)
    out.update(responses(o,record,[full],controls=False))
    a = pd.read_csv("mceg/evidence/sulfide_links.csv")
    a = a[(a.target==2.07405)&a.hit.notna()&(abs(a.vel)<12.)]
    assert set(a.u)=={12249,53856,17201,14058}
    db = MdbExomol("H2S/1H2-32S/AYT2",nurange=[4821.2,4821.5],local_databases=".",
                   broadf=False,broadf_download=False,engine="pytables")
    take = np.min(abs(db.nu_lines[:,None]-a.nu.values),axis=1)<2.e-6
    assert take.sum()==4
    db.apply_mask_mdb(take)
    group = q[6]*o.units*np.asarray(OpaDirect(db,x).xsmatrix(t,p))
    four = np.minimum(group,full)
    err = np.max(abs(change(-four)-change(-group)))
    print(c,"interpolation",err,"matched",record["mesh_matched"])
    assert err<.001
    out.update(no_four=change(-four),no_other=change(four-full),twice=change(four))
    for ppm in (25,35,45,60):
        scale = ppm/record["h2s"]
        out[f"ppm{ppm}"] = change((scale-1.)*full)
        out[f"drop{ppm}"] = change((scale-1.)*full-scale*four)
    d = water(48,1.e-26)
    d = d[abs(C*np.log(1.e4/d.nu/2.07405))<20.]
    main = d[(d.u==345485)&(d.l==376864)]
    assert len(main)==1
    for label,rows in [("line",main),("bulk",d)]:
        tau = q[0]*o.units*xs(x,rows,BASE,t,p)
        assert (opacity-tau).min()>-1.e-8
        out[label] = change(.1*tau)
        out["blend_"+label] = out[label]
    for k in ("w24","no_ch4","no_nh3","no_co2"):
        out["blend_"+k] = .5*out[k]
    return out


if __name__=="__main__":
    for c in "AB":
        np.savez_compressed(f"{sys.argv[1]}_{c}.npz",**compute(c))
