"""Transfer matched methane data to MM and replace minor isotopes once."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from catalog import BASE,C
from disk import integrate,rings
from exojax.rt.emis import ArtEmisPure
from hitran_lines import strength
from methane_match import hitran

E = Path("mceg/evidence")


def summary(h,a,old):
    old["S"] = strength(old,1300.)
    rows = []
    for t in pd.read_csv(E/"open.csv").target:
        def near(d,col="wav"):
            return d[abs(C*np.log(1.e4/t/d[col]))<35.]
        b = near(h)
        c = near(old)
        z = near(a,"nu")
        tight = z[z.tight]
        row = dict(target=t,matched=len(z),strict=len(tight),before=tight.S.sum(),
                   after=tight.hit_S.sum(),missing=b[(b.iso==1)&(b.A==0)].S.sum())
        for i in [1,2,3]:
            d = b[b.iso==i]
            row[f"new{i}"] = d.S.sum()
            row[f"old{i}"] = c[c.iso==i].S.sum()
        iso = b[b.iso==2].nlargest(1,"S")
        if len(iso):
            r = iso.iloc[0]
            row.update(main13=r.wav,v13=C*np.log(1.e4/t/r.wav),S13=r.S,
                       prev13=(abs(c[c.iso==2].wav-r.wav)<.01).sum())
        rows.append(row)
    pd.DataFrame(rows).to_csv("methane_coverage.csv",index=False,float_format="%.11g")


def water(z,sites):
    from bt2_rotation import standard
    from opacity import water_lines,xs
    x,t,p = [z[k] for k in ("grid","temp","pressure")]
    a = water_lines(x)
    r = abs(a.nu.values[:,None]-1.e4/sites)
    a["site"] = sites[r.argmin(1)]
    a = a[r.min(1)<2.5]
    d = pd.read_csv(E/"bt2_rotation.csv").query("method=='far'")
    grid = {(site,j):g.sort_values("T") for (site,j),g in d.groupby(["site","jl"])}
    delta = np.zeros_like(z["opacity"])
    for (site,j,l),part in a.groupby(["site","jl","ju"]):
        w = grid.get((site,j))
        if w is None or len(w)<2:
            continue
        temp = w["T"].values
        factor = np.interp(np.log(t),np.log(temp),w["median"].values/standard(j,l,temp))
        delta += xs(x,part,BASE,t,p*factor)-xs(x,part,BASE,t,p)
    return delta*z["units"]*z["vmr"][0]


def build(c,m,layer,h,a,old,sites):
    from trace_opacity import absorption
    from volatiles import hitran as earth
    z = dict(np.load(f"data/{layer}_{c}_layers.npz"))
    ref = np.load(f"data/waterBand{m}_{c}.npz")
    x,t,p,q = [z[k] for k in ("grid","temp","pressure","vmr")]
    art = ArtEmisPure(.001,50.,len(t),nu_grid=x,nstream=24)
    ring = rings(art.mus,art.weights,.75,z["spin"])
    def emit(delta):
        total = z["opacity"]+delta
        assert total.min()>-1.e-8
        return integrate(np.asarray(art.run_intensity(total.clip(0.),t)),ring)[::-1]
    base = emit(0.)
    norm = np.quantile(base,.8)
    np.testing.assert_allclose(base/norm,ref["flux"],atol=1.e-9)
    def flux(change):
        return (emit(change)-base)/norm
    out = {k:v for k,v in ref.items() if k in ("grid","flux","far") or k.startswith("blend_")}
    o = SimpleNamespace(grid=x,bg=dict(temp=t,pressure=p,h2=.85),units=z["units"],tau=z["opacity"])
    def mm(d):
        return q[5]*absorption(o,"CH4",d.sort_values("nu"))
    a = a[a.nu.between(x[0]-6.,x[-1]+6.)]
    # Splitting a MODIT sum changes the width mesh and the clipping of
    # Fourier side lobes. Rebuild the complement once and put back the
    # entire candidate set in every case, including the internal reference.
    from mm_opacity import weak
    from trace_opacity import read
    blocks = range(int((x[0]-9.)//100),int((x[-1]+9.)//100)+1)
    bins,table,_ = weak(blocks)
    rest = q[5]*absorption(o,"CH4",bins,table=lambda v:table(np.clip(v,750.,2000.)))
    del bins,table
    b = a[a.ratio.between(.5,2.)]
    strong = read("CH4",x)
    def keys(frame):
        return frame.u.to_numpy("int64")*2**32+frame.l.to_numpy("int64")
    idx = pd.Index(keys(b)).get_indexer(keys(strong))
    removed = idx>=0
    np.testing.assert_array_equal(np.sort(idx[removed]),np.arange(len(b)))
    np.testing.assert_allclose(strong.nu.values[removed],b.nu.values[idx[removed]],rtol=0.,atol=1.e-9)
    print(m,c,"complement",len(strong),len(b),flush=True)
    rest += q[5]*absorption(o,"CH4",strong[~removed])
    del strong,idx,removed
    offset = rest-z["ch4"]
    native = rest+mm(b)
    out["restore"] = flux(native-z["ch4"])
    for name,use in [("strict",b.tight),("wide",np.ones(len(b),bool))]:
        shifted = b.assign(nu=np.where(use,b.hit,b.nu),el=np.where(use,b.hit_El,b.el))
        revised = shifted.assign(A=np.where(use,b.hit_A,b.A))
        out[name+"_position"] = flux(offset+mm(shifted))
        updated = rest+mm(revised)
        out[name] = flux(updated-z["ch4"])
        if name=="strict":
            best = updated
    # Minor isotope intensities already include the HITRAN isotope fractions.
    # Use the HITEMP air-width proxy for the difference of two terrestrial lists.
    o.bg["temp"] = t.clip(max=2500.)
    def minor(d,mass=17.):
        return 1.e6*q[5]*earth(o,mass,d[d.iso.isin([2,3])])
    new = minor(h)
    out["minor"] = flux(new)
    out["old_minor"] = flux(minor(old))
    if m==77:
        ht = np.load(f"data/slabCO_{c}_layers.npz")
        diff = ht["ch4"]-z["ch4"]
        np.testing.assert_allclose(z["opacity"]+diff,ht["opacity"],atol=1.e-9)
        main = 1.e6*q[5]*earth(o,16.,old[old.iso==1])
        out["hot"] = flux(diff)
        out["hot_restore"] = flux(main+minor(old,16.)-z["ch4"])
        out["hot_revised"] = flux(main+new-z["ch4"])
    joint = new+.9882741*best-z["ch4"]
    out["joint"] = flux(joint)
    far = water(z,sites)
    np.testing.assert_allclose(flux(far),out["far"],atol=1.e-9)
    out["far_joint"] = flux(far+joint)
    print(m,c,len(a),*(max(abs(out[k])) for k in ("strict","minor","joint","restore")),
          max(abs(out["hot"]-out["hot_restore"])) if m==77 else 0.,flush=True)
    return out


if __name__=="__main__":
    name,*args = sys.argv[1:]
    h = hitran()
    a = pd.concat(pd.DataFrame(dict(np.load(f))) for f in sorted(Path("data").glob("mmHits*.npz")))
    with np.load("data/methane.npz") as z:
        use = ((z["wav"]>=4200.)&(z["wav"]<=4450.) if args and args[0]=="77" else
               np.isin(z["iso"],[2,3]) if args else slice(None))
        old = pd.DataFrame({k:z[k][use] for k in z})
    if not args:
        summary(h,a,old)
    else:
        m,layer,*sites = args
        for c in "AB":
            out = build(c,int(m),layer,h,a,old,np.array(sites,float))
            np.savez_compressed(f"{name}_{c}.npz",**out)
