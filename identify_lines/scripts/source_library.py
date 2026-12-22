"""Predict trace-species omissions and water changes on the same rotating disk."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from anchors import groups, predict, shifts
from blends import opacity
from hydrides import iron
from model import Order
from opacity import BASE, xs
from rr_science import rotate
from sulfur import depth
from trace_fit import fit, install, trace

# Additional lines connected to the virtual 282830 and the 227941 profile test.
EXTRA = {86: (282830,263938,289269), 87: (282830,313757), 103: (227941,198184,198185)}

# Five E-A windows from Silva-Andrade et al. (2026), Table 1. Identify
# their air wavelengths in the Hargreaves vacuum list, including two pairs.
FEH_AIR = [16245.594,16245.746,16271.777,16284.665,16299.496,16377.403,16377.688]


def iron_groups():
    d = pd.read_csv("data/FeH_Hargreaves2010.csv",comment="#")
    index = [abs(1.e8/d.wavenumber/1.0002732-a).idxmin() for a in FEH_AIR]
    refs = d.wavenumber.values[index]
    np.testing.assert_allclose(1.e8/refs/1.0002732,FEH_AIR,rtol=0.,atol=.002)
    v = lambda u:abs(299792.458*np.log(1.e4/u/1.62739))
    center = d.iloc[v(d.wavenumber.values).argmin()]
    np.testing.assert_allclose(center.wavenumber,6144.7866211,rtol=0.,atol=1.e-6)
    return (lambda u:v(u)<3.),(lambda u:v(u)<25.),(lambda u:np.isin(u,refs))


def iron_tests(o,ppm):
    single,local,strong = (ppm*iron(o,group) for group in iron_groups())
    return dict(single10=o.response(9*single),local10=o.response(9*local),
                no_local=o.response(-local),no_strong=o.response(-strong))


def windows(m):
    sites = list(groups()[0].get(m,[]))
    if m==106:
        row, = pd.read_csv("neighbors.csv").query("order==106").itertuples()
        upper,lower = (tuple(map(int,x.split())) for x in (row.upper,row.lower))
        sites.append((row.target,*upper,*lower))
    if m==99:
        sites.extend(s for s in groups()[0][100] if s[0]==1.79740)
    return sites


def changes(o):
    main,alt = {},{}
    for site in windows(o.m):
        if o.m==106:
            net,alternative = shifts()
            main.update({i:net[i] for i in site[1:]})
            alt.update({i:alternative["trend"][i] for i in site[1:3]})
            continue
        proposals = dict(predict(site))
        main.update(proposals["endpoints"])
        if len(proposals)>1:
            alt.update(list(proposals.values())[-1])
    main.update({i:shifts()[0][i] for i in EXTRA.get(o.m,())})
    if main:
        yield "w24",o.level_response(main)
    if alt:
        yield "alternative",o.level_response(main|alt)
    if 289313 in main:
        yield "spin",o.level_response({289313:main[289313]})
    if 282830 in main:
        yield "virtual",o.level_response({282830:main[282830]})
    if o.m==103:
        b = o.bg
        line = o.lines.query("u==227941 and l==198184")
        assert len(line)==1
        wide = xs(o.grid,line,BASE,b["temp"],2*b["pressure"],b["h2"],b["wings"])
        yield "wide",o.response(wide*o.units*5.e-4*np.exp(o.p[0])-o.absorption(line))


def local(o,record,parts):
    """Allow errors in the trace abundances and overlapping water profiles."""
    from crowding import local_modes
    sites = windows(o.m)
    if o.m==103:
        sites.append((1.73535,227941,198184))
    if o.m==90:
        sites.append((1.98139,))
    if o.m==87:
        # The two K predictions share a window. Select the neighbours once.
        sites = [sites[0],(2.05760,245991,276789,282830,313757)]
    if o.m in (76,77,78,79,81,82,83,86,92,101,110,118,119):
        sites.extend((t,) for t in pd.read_csv("table4.csv").query("order==@o.m").rest_um
                     if all(abs(t-s[0])>.00015 for s in sites))
        if o.m==82:
            sites.append((2.18466,))
    modes = [local_modes(o,site)[0] for site in sites]
    modes.append(np.column_stack([o.response(.5*g) for g in parts]))
    # Orthogonal compression retains the covariance of the nuisance modes.
    g = np.column_stack(modes)
    u,s,_ = np.linalg.svd(g,full_matrices=False)
    keep = s>1.e-6*s[0]
    assert np.linalg.norm(s[~keep])<1.e-5*np.linalg.norm(s)
    out = {"blend_"+str(i):u[:,i]*s[i] for i in np.flatnonzero(keep)}
    net,alternative = shifts()
    for uid in sorted({site[1] for site in sites if len(site)>1}):
        out["u"+str(uid)] = o.level_response({uid:net[uid]})
    if o.m in (87,102):
        for name,a in [("reverse",-1.),("half",.5),("larger",1.5),("double",2.)]:
            out[name] = o.level_response({282830:a*net[282830]})
        if o.m==87:
            out["nearby"] = o.level_response({245991:alternative["trend"][245991]})
            out["together"] = o.level_response({245991:alternative["trend"][245991],
                                                282830:net[282830]})
    return out


def k_blends(o,record,parts):
    """Separate the line groups tested against the two hot laboratory spectra."""
    from trace_opacity import absorption
    out = local(o,record,parts)
    ammonia = trace(o,"NH3")
    for k in ("precise","other"):
        out["no_nh_"+k] = o.response(-record["nh3"]*ammonia[k])
    if o.m==83:
        for gas,idx,key in [("CH4",1,"eight"),("NH3",2,"highj")]:
            d = pd.read_csv(f"mceg/evidence/trace{gas}_83_lines.csv")
            if gas=="CH4":
                d = d[(d.unc<=.01)&(d.s>5.e-24)&(abs(d.v)<20.)]
                assert len(d)==8
            else:
                d = d[d.u==3204371]
                assert len(d)==1
            tau = 1.e-6*record[gas.lower()]*absorption(o,gas,d)
            group = np.minimum(tau,parts[idx])
            record["clip_"+key] = np.max(abs(o.response(-group)-o.response(-tau)))
            out["no_"+key] = o.response(-group)
            out["more_"+key] = o.response(.5*group)
    return out


def sulfur_table(m):
    lines = pd.DataFrame(dict(np.load("data/ayt"+("K" if m<90 else "")+".npz")))
    if m==89:
        # The detector straddles the nominal file boundary at 5000 cm^-1.
        lines = pd.concat([lines,pd.DataFrame(dict(np.load("data/ayt.npz")))])
        lines = lines[lines.nu.between(4920.,5080.)]
        assert not lines.duplicated(["u","l"]).any()
        path = Path("H2S/1H2-32S/AYT2")
        if not path.exists():
            path.mkdir(parents=True)
            for ext in (".pf",".states.bz2",".def"):
                src = Path("data/1H2-32S__AYT2"+ext)
                (path/src.name).hardlink_to(src)
            for b,d in lines.groupby((lines.nu//1000).astype(int)):
                dst = path/f"1H2-32S__AYT2__0{b}000-0{b+1}000.trans.bz2"
                d[["u","l","A"]].to_csv(dst,sep=" ",index=False,header=False)
    return lines


def make(tag,m,methane,ammonia,extra=None,compare=False,holdout=()):
    lines = sulfur_table(m)
    hidden = np.r_[pd.read_csv("anchors.csv").target,1.62640,2.0574958,2.0781117,2.0720831,1.7407658]
    if m==110:
        hidden = np.r_[hidden,np.array(FEH_AIR)*1.0002732e-4]
    records = []
    for c in "AB":
        o = Order(c,m,np.r_[hidden,holdout])
        ch4 = opacity(o,"CH4")*1.e-6 if methane=="inline" else trace(o,methane)["full"]
        species = {"h2s":(depth(o,lines),20.,45.),"ch4":(ch4,20.,400.)}
        if m>=99:
            species["feh"] = iron(o),.001,.05
        if ammonia:
            species["nh3"] = trace(o,ammonia)["full"],2.,75.
        gases,prior,cap = map(np.asarray,zip(*species.values()))
        x = fit(o,gases,o.keep,prior,cap)
        parts = install(o,x,gases,prior)
        ppm = prior*np.exp(x[7:])
        record = dict(**o.diagnostics(),**dict(zip(species,ppm)))
        grid = rotate(o)
        o.p[3:] = 0.
        o.p[4] = -np.log(np.quantile(o.observe(o.flux,o.p),.8))
        flux = o.observe(o.flux,o.p)
        delta = {"no_"+k:o.response(-z) for k,z in zip(species,parts)}
        if compare:
            assert methane=="MMfull"
            mm = trace(o,methane)
            for k in ("precise","other"):
                delta["no_"+k] = o.response(-record["ch4"]*mm[k])
            for name in ("MM2024","HITEMP"):
                delta[name] = o.response(record["ch4"]*(trace(o,name)["full"]-mm["full"]))
        delta.update(changes(o))
        if m in (90,110):
            delta["sulfur25"] = o.response(25.*gases[0]-parts[0])
        if m==110:
            delta.update(iron_tests(o,record["feh"]))
        if extra:
            delta.update(extra(o,record,parts))
        assert all(np.isfinite(d).all() and (k.startswith("blend_") or (flux+d).min()>0)
                   for k,d in delta.items())
        np.savez(f"{tag}_{c}.npz",grid=grid,flux=flux,**delta)
        records.append(record|{"max_"+k:np.max(abs(v)) for k,v in delta.items()
                               if not k.startswith("blend_")})
        print(c,m,ppm,flush=True)
    pd.DataFrame(records).to_csv(tag+"_controls.csv",index=False,float_format="%.11g")


if __name__=="__main__":
    tag,m,ch4,nh3,*flags = sys.argv[1:]
    make(tag,int(m),ch4,{"0":None,"1":"NH3"}.get(nh3,nh3),
         k_blends if "--lab" in flags else local if "--local" in flags else None,
         "--compare" in flags)
