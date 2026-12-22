"""Transfer the free-chemistry fits of de Regt et al. to an ExoJAX column."""

import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.interpolate import PPoly

from ammonia_transfer import UPPER,delta,family
from blends import opacity as methane_opacity
from check_atlas import C
from disk import integrate,rings
from exojax.opacity.opacont import OpaCIA
from exojax.rt.emis import ArtEmisPure
from hitran_lines import DTYPE,records
from k_column import BASE,CO,HF,MMW,diatomic,read,absorption,share_widths,water_lines,xs
from mm_opacity import weak
from model import updates
from opacity import MASS,cia
from sulfur import depth
from volatiles import hitran

# Table C.1, arXiv:2602.03409. The VMRs are log10, as are P3 and P_base.
# The last two VMRs use the disequilibrium value for CO2 in A (upper
# limit in free chemistry) and the free-chemistry value for H2-18O.
PARAMS = {
    "A": (4.96,14.76,1191.,-.35,1.01,.60,[.20,.218,.051,.30,.11],
          -1.16,.52,1.02,[-3.402,-3.146,-5.01,-7.30,-6.15,-5.22,-4.35,-7.09,-6.06]),
    "B": (4.73,24.79,1149.,-.24,1.60,.54,[.22,.219,.091,.28,.06],
          -4.18,1.58,10.63,[-3.541,-3.309,-5.18,-7.45,-6.03,-5.03,-4.49,-5.37,-6.03]),
}


def column(c,x,layers):
    logg,spin,t0,p0,dp,dm,g,kappa,base,sed,vmr = PARAMS[c]
    gravity = 10.**logg
    art = ArtEmisPure(.001,50.,layers,nu_grid=x,nstream=24)
    p = np.asarray(art.pressure)
    # Integrate the linear gradient and power-law cloud within each layer.
    # See de Regt et al. (2025), A&A 696 A225, equations 9 and 10.
    knots = np.array([-5.,p0-dm,p0,p0+dp,3.])
    slope = np.diff(g[::-1])/np.diff(knots)
    integral = PPoly(np.array([slope,g[:0:-1]]),knots).antiderivative()
    temp = t0*10.**(integral(np.log10(p))-integral(p0))
    edges = np.r_[p/np.sqrt(p[1]/p[0]),p[-1]*np.sqrt(p[1]/p[0])]
    np.testing.assert_allclose(np.diff(edges),art.dParr)
    a = np.minimum(edges/10**base,1.)**(sed+1)
    cloud = (1.e6*10**(base+kappa)/gravity/(sed+1)*np.diff(a))[:,None]
    units = np.asarray(art.opacity_profile_xs(np.ones((layers,1)),np.ones(layers),MMW,gravity))
    cont = np.zeros((layers,len(x)))
    for partner,f in [("H2",.85),("He",.15)]:
        logac = OpaCIA(cia(partner),x).logacia_matrix(temp)
        cont += np.asarray(art.opacity_profile_cia(logac,temp,.85,f,MMW,gravity))
    o = SimpleNamespace(grid=x,bg=dict(temp=temp,pressure=p,h2=.85),units=units,tau=cont+cloud)
    return o,art,spin,10.**np.array(vmr)


def sulfur_tests(o,vmr,full,opacity,emit):
    """Remove individual AYT2 groups from the same atmosphere at 1.98139 um."""
    from copy import copy
    from exojax.database.exomol.api import MdbExomol
    from exojax.opacity.lpf.api import OpaDirect
    db = MdbExomol("H2S/1H2-32S/AYT2",nurange=[5046.8,5047.4],local_databases=".",
                   broadf=False,broadf_download=False,engine="pytables")
    def group(*nu):
        m = copy(db)
        mask = np.any(abs(db.nu_lines[:,None]-np.array(nu))<2.e-6,axis=1)
        assert mask.sum()==len(nu)
        m.apply_mask_mdb(mask)
        op = OpaDirect(m,o.grid)
        return vmr*o.units*np.asarray(op.xsmatrix(o.bg["temp"],o.bg["pressure"]))
    g = dict(red=group(5046.869420,5046.869567),middle=group(5046.896325,5046.896849),
             blue=group(5047.143037,5047.143243),wing=group(5047.280120))
    selected = sum(g.values())
    g.update(seven=selected,rest=full-selected,center=g["red"]+g["middle"])
    # Check the effect of subtracting direct profiles from a gridded opacity.
    base = emit(opacity)
    direct = emit(opacity-selected)
    clipped = emit(opacity-np.minimum(full,selected))
    print("Sulfur clipping",abs(direct-clipped).max()/base.max(),flush=True)
    assert abs(direct-clipped).max()/base.max()<.001
    out = {"no_"+k:emit(opacity-z)-base for k,z in g.items()}
    for ppm in [10,20,25,35,45,60]:
        out["ppm"+str(ppm)] = emit(opacity+(ppm*1.e-6/vmr-1)*full)-base
    return out


def build(c,orders,layers,methane,save=None,groups=False):
    lo,hi = [np.load(f"data/op_{c}{m}.npz")["grid"][i] for m,i in [(orders[0],0),(orders[-1],-1)]]
    x = lo*np.exp(np.arange(0.,C*np.log(hi/lo)+.75,.75)/C)
    o,art,spin,q = column(c,x,layers)
    t,p = o.bg["temp"],o.bg["pressure"]
    def lines(d,base):
        return o.units*xs(x,d,base,t,p)
    water = water_lines(x)
    tau = {"water":q[0]*lines(water,BASE)}
    for name,b,a in [("co",CO,q[1]),("hf",HF,q[3]),("minor","data/13C-16O__Li2015",q[2])]:
        d,_ = diatomic(b,x)
        if name=="minor":
            # Use the major-isotope widths with the minor partition function.
            MASS[b] = 29.
            share_widths("13C-16O")
        tau[name] = a*lines(d,b)
    print(c,"water, CO and HF",t[[0,-1]],flush=True)
    # CoYuTe's supplied partition function ends at 2000 K. Check the
    # escaping fraction from the deeper layers after all opacities are in.
    o.bg["temp"] = t.clip(max=2000.)
    tau["nh3"] = q[4]*absorption(o,"NH3",read("NH3",x))
    if 81 in orders:
        d = family()
        b = d[d.family]
        old = delta(o,b,1.e6*q[4])
        six = delta(o,b[b.u.isin(UPPER)],1.e6*q[4])
    o.bg["temp"] = t
    if methane=="MM":
        tau["ch4"] = q[5]*absorption(o,"CH4",read("CH4",x))
        bins,table,_ = weak(range(int((lo-9)//100),int((hi+9)//100)+1))
        tau["ch4"] += q[5]*absorption(o,"CH4",bins,table=lambda u:table(np.clip(u,750.,2000.)))
    else:
        assert methane=="HITEMP"
        o.bg["temp"] = t.clip(max=2500.)
        tau["ch4"] = q[5]*methane_opacity(o,"CH4")
        o.bg["temp"] = t
    print(c,"NH3 and methane",flush=True)
    sulfur = "aytK" if hi<5000 else "ayt"
    tau["h2s"] = 1.e6*q[6]*depth(o,pd.DataFrame(dict(np.load(f"data/{sulfur}.npz"))))
    for tag,name,iso,mass,a in [("co2","CO2",[b"1",b"2",b"3"],44.,q[7]),
                                ("h218o","H2O",[b"2"],20.,q[8]/.00199983)]:
        z = np.fromfile(f"data/hitran/{name}.par",dtype=DTYPE)
        tau[tag] = 1.e6*a*hitran(o,mass,records(z[np.isin(z["iso"],iso)]))
    opacity = o.tau+sum(tau.values())
    assert np.all(np.isfinite(opacity)) and np.all(opacity>=0)
    if save:
        np.savez_compressed(f"{save}_{c}_layers.npz",grid=x,temp=t,pressure=p,spin=spin,
                            vmr=q,units=o.units,opacity=opacity,co=tau["co"],ch4=tau["ch4"])
    kernel = rings(art.mus,art.weights,.75,spin)
    def emit(z):
        intensity = np.asarray(art.run_intensity(z.clip(0.),t))
        return integrate(intensity,kernel)[::-1]
    current = emit(opacity)
    scale = np.quantile(current,.8)
    # Replace the deep atmosphere by a dark boundary as a sensitivity test.
    deep = integrate(np.asarray(art.run_intensity(opacity,np.where(t>2000.,30.,t))),kernel)[::-1]
    info = dict(component=c,layers=layers,spin=spin,tmin=t.min(),tmax=t.max(),
                tau_min=opacity.sum(0).min(),deep_max=abs(current-deep).max()/scale)
    out = dict(grid=C*np.log(1.e4/x[::-1]))
    if 81 in orders:
        base = emit(opacity+old)
        out.update(six=emit(opacity+old-six)-base,all=current-base,other=emit(opacity+six)-base,
                   remove=emit(opacity-tau["nh3"])-base)
        out.update(nh3=emit(opacity+tau["nh3"]*.5)-current,methane=emit(opacity+tau["ch4"]*.5)-current)
    else:
        base = current
        for k in ["nh3","ch4","minor","h218o","h2s","co2","hf"]:
            out["no_"+k] = emit(opacity-tau[k])-base
    shift = updates(0.)
    du,dl = water.u.map(shift).fillna(0.),water.l.map(shift).fillna(0.)
    use = (du!=0)|(dl!=0)
    changed = water.assign(nu=water.nu+du-dl,el=water.el+dl)
    dw = q[0]*(lines(changed[use],BASE)-lines(water[use],BASE))
    out["water_w24" if 81 in orders else "w24"] = emit(opacity+dw)-current
    if groups:
        assert orders==[90]
        test = groups if callable(groups) else sulfur_tests
        out.update(test(o,q[6],tau["h2s"],opacity,emit))
        for k in ("no_nh3","no_ch4","no_co2","no_h218o","w24"):
            out["blend_"+k] = .5*out[k]
    out["flux"] = base
    for k in out.keys()-{"grid"}:
        out[k] /= scale
        assert np.isfinite(out[k]).all(),k
        info[k] = np.max(abs(out[k][90:-90]))
    print(info,flush=True)
    return out,info


if __name__=="__main__":
    name,methane,n,*ms = sys.argv[1:]
    save = name if ms[-1]=="--layers" else None
    groups = ms[-1]=="--sulfur"
    if ms[-1]=="--sulfide-widths":
        from sulfide_profiles import gradient_test as groups
    if save or groups:
        ms.pop()
    rows = []
    for c in "AB":
        data,info = build(c,list(map(int,ms)),int(n),methane,save,groups)
        np.savez_compressed(name+"_"+c+".npz",**data)
        rows.append(info)
    pd.DataFrame(rows).to_csv(name+"_column.csv",index=False,float_format="%.10g")
