"""Check the rank and conditional evidence for the individual NH3 shifts."""

import numpy as np
import pandas as pd

from eso_register import load
from eso_offsets import C,E,SITE,atmosphere,fit,identity,models,orthramp_gaussian,registered


def check(d,key,cut):
    x = d["x"]-C*np.log(SITE)
    use = d["good"]&(d["tr"]>=cut)&(abs(x)<=50.)
    assert not (use&d["train"]).any()
    y,r = d["pred"],d["resid"]
    w = d["white"](use)
    j = np.column_stack([y,x*y/50.,d["shift"]])
    names = ["updated","move_pair","move_others","move_1373115","move_1947768",
             "weak","strong","wide","w24","current_w24"]
    g = np.column_stack([d["response"][k] for k in names])
    n = use.sum()
    def pad(a):
        return np.pad(w(a),[(0,128-n),(0,0)][:a.ndim])
    p = orthramp_gaussian(pad(r),pad(j),pad(g),np.ones(128),gaussian_modes=pad(d["control"]))
    z = np.asarray(p["normal_residual"])
    v = dict(zip(names,np.asarray(p["normal_responses"]).T))
    def gain(g,a=z):
        return g@(2*a-g)
    def compare(a,b):
        return a@b/np.linalg.norm(a)/np.linalg.norm(b)
    def free(a,b):
        q = a-b*(a@b)/(b@b)
        return gain(q),q@q
    a,b = v["move_1373115"],v["move_1947768"]
    pair,full = v["move_pair"],v["updated"]
    strength = (v["strong"]-v["weak"])*5.
    width = v["wide"]/.3
    # Compare the same position change with a free local normalization of
    # the old six lines, and again with a free pressure width as well.
    q = np.linalg.qr(np.column_stack([strength,width]))[0]
    def residual(g):
        return g-q@(q.T@g)
    row = dict(**key,cut=cut,pixels=n,full=gain(full),pair=gain(pair),pair_cos=compare(a,b),
               pair_norm=pair@pair,a_norm=a@a,b_norm=b@b,shape_norm=full@full,
               a_free_b=free(a,b)[0],b_free_a=free(b,a)[0],
               a_leverage=free(a,b)[1],b_leverage=free(b,a)[1],
               pair_after_others=gain(full)-gain(v["move_others"]),
               others_after_pair=gain(full)-gain(pair),
               water=gain(v["current_w24"])-gain(v["w24"]),
               free_strength=free(full,strength)[0],free_both=gain(residual(full)),
               fraction=residual(full)@residual(full)/(full@full))
    # Undo the whitening of the data rows for displaying the projected
    # profiles. The prior rows remain in all scores and norms above.
    eye = np.zeros((len(x),n))
    eye[use] = np.eye(n)
    t = np.column_stack([z,full,pair,a,b])[:n]
    profile = np.linalg.solve(w(eye),t)/(d["tr"][use,None]*d["contrast"])
    prof = pd.DataFrame(dict(**key,cut=cut,v=x[use],**dict(zip(
        ["residual","updated","pair","first","second"],profile.T))))
    return row,prof


def run():
    log = pd.read_csv(E/"eso_split.csv").query("chip==53 and frame>=2")
    lamp = pd.read_csv(E/"eso_lsf.csv").query("chip==53")
    data = np.load("data/eso_split.npz")
    x = load(data,log.key.iloc[0])[0]
    atm = atmosphere(x[0]-30.,x[-1]+30.)
    ids = identity()
    centers = np.unique(np.r_[pd.read_csv("table4.csv").rest_um,pd.read_csv("anchors.csv").target])
    rows,profiles = [],[]
    for r in log.itertuples():
        c = ids[r.trace]
        u,f,e,_ = registered(data,r.key,lamp)
        spec = np.exp(u/C),None,None,f,e**2
        model,_,_ = models("nhAlt",c)
        d = fit(spec,r.bvc,17. if c=="A" else 20.,atm,model,centers,60000.)
        for cut in [.85,.95]:
            row,prof = check(d,dict(frame=r.frame,component=c),cut)
            rows.append(row)
            profiles.append(prof)
    z = pd.DataFrame(rows)
    alt = pd.read_csv(E/"esoAlt_scores.csv").query(
        "power==60000 and method=='dual' and scale==1 and proposal=='updated'")
    ref = z.merge(alt,on=["frame","component","cut"],validate="1:1")
    assert len(ref)==16
    np.testing.assert_allclose(ref.full,ref.projected,atol=1.e-8)
    z.to_csv("nh_shape.csv",index=False,float_format="%.10g")
    pd.concat(profiles).to_csv("nh_projected.csv",index=False,float_format="%.10g")
    print(z.groupby(["cut","component"]).median().round(3).T)


if __name__=="__main__":
    run()
