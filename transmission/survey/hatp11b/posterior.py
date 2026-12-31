"""Posterior intervals, replicate uncertainties and conditional detector draws."""
import sys
import numpy as np
from scipy.linalg import solve_triangular, cholesky
from scipy.special import logsumexp
from scipy import sparse

from atmosphere import F_INDEX, GASES, NAMES
from contrast import operators
from likelihood import measure, pieces, ARMS, OFFSET
from response import SPOTS
from trial import WORK, OUT, read, save, digest


def quantile(x, w):
    order = np.argsort(x)
    mid = np.cumsum(w[order])-.5*w[order]
    return np.interp([.05,.5,.95], mid/w.sum(), x[order])


def weights(logm):
    return logm-logsumexp(logm, axis=0)


def pooled(root, model="all"):
    info = read(root / "replay.json")
    if digest(root / "mass.npz") != info["files"]["mass.npz"]:
        raise ValueError("Unverified posterior")
    with np.load(root / "mass.npz") as f:
        raw = dict(f)
    calls = [v for v in info["slots"].values() if v["model"] == model]
    idx = [np.arange(v["start"],v["end"]) for v in calls]
    if len({v["job"] for v in calls}) < 2:
        raise ValueError("Need independent replicates")
    seeds = [read(WORK / row["job"] / "samples.json")[model]["seed"] for row in calls]
    if len(seeds) != len(set(seeds)):
        raise ValueError("Repeated sampling seed")
    indices = np.concatenate(idx)
    mass = raw["base"][:, None]+raw["logl"]
    guided = raw["base"][:, None]+raw["guide"]
    logw = weights(mass[indices])
    ess = np.exp(-logsumexp(2.*logw, axis=0))
    peak = np.exp(logw.max(0))
    runs = np.repeat(np.arange(len(idx)), [len(q) for q in idx])
    z = np.stack([logsumexp(mass[i], axis=0) for i in idx])
    guide = np.stack([logsumexp(guided[i], axis=0) for i in idx])
    estimates = dict(model=model, seeds=seeds, calls=[v["job"] for v in calls],
                     counts=[len(q) for q in idx], z_runs=z.tolist(), guide_runs=guide.tolist(),
                     z=(logsumexp(z, axis=0)-np.log(len(z))).tolist(),
                     spread=np.ptp(z, axis=0).tolist(), ess=ess.tolist(), peak=peak.tolist(),
                     support=bool(np.all(ess>=500) and np.all(peak<=.05)))
    return raw["p"][indices], logw, runs, indices, estimates


def spectra(root, band):
    name = band+".npy"
    if digest(root/name) != read(root/"replay.json")["files"][name]:
        raise ValueError("Changed spectra")
    return np.load(root/name, mmap_mode="r")


def illumination(raw, ratios, par, f):
    t = 4800.-par[:,9]
    i = np.clip(np.searchsorted(SPOTS,t)-1, 0, len(SPOTS)-2)
    u = ((t-SPOTS[i])/(SPOTS[i+1]-SPOTS[i]))[None,:,None]
    color = ((1.-u)*ratios[:,i]+u*ratios[:,i+1]).transpose(1,0,2)
    denom = 1.+f[:,None]*(color[:,0]-1.)
    mean = raw[:,0]/denom
    tangent = (raw[:,1:]-mean[:,None]*f[:,None,None]*color[:,1:])/denom[:,None]
    return np.concatenate([mean[:,None], tangent], axis=1)


def sample_model(rng, p, raw, colors, logw, b, n, validation=False):
    # Systematic resampling of the stored weighted posterior.
    i = np.searchsorted(np.cumsum(np.exp(logw)), (rng.uniform()+np.arange(n))/n)
    rng.shuffle(i)
    f = rng.uniform(0.,.2,n) if validation else p[i,F_INDEX[b]]
    out = np.empty((n, 3, raw.shape[-1]))
    for start in range(0,n,256):
        s = slice(start,start+256)
        out[s] = illumination(raw[i[s]], colors, p[i[s]], f[s])
    return out


def fitted_draws(rng, pred, data, b, native, validation=False):
    """Condition calibration on the actual fit vector only. G2 stays unconditional."""
    n, _, k = pred.shape
    model = np.empty((n,k))
    diagnostics = []
    for sl, a, _ in pieces(b, data):
        if native and b == "G":
            a = sparse.eye(a.shape[1], format="csr")
        if validation:
            cal = rng.normal(size=(n,3))
        else:
            l = cholesky(a @ data["covariance"][sl, sl] @ a.T, lower=True)
            w = solve_triangular(l, a.toarray(), lower=True)
            offset = w @ np.full(a.shape[1], OFFSET)
            cal = np.empty((n,3))
            for i in range(0,n,384):
                j = slice(i,i+384)
                block = pred[j,:,sl].copy()
                block[:,0] = data["y"][sl]-block[:,0]
                u = (block.reshape(-1,a.shape[1]) @ w.T).reshape(len(block),3,-1)
                v = u[:,0].copy()
                u[:,0] = offset
                cov = np.linalg.inv(np.eye(3)+u @ u.transpose(0,2,1))
                mean = (cov @ (u @ v[...,None]))[:,:,0]
                cal[j] = mean+(np.linalg.cholesky(cov) @ rng.normal(size=(len(u),3,1)))[:,:,0]
        model[:,sl] = (pred[:,0,sl]+OFFSET*cal[:,:1]+
                        np.sum(cal[:,1:,None]*pred[:,1:,sl], axis=1))
        diagnostics.append(np.quantile(cal*np.array([OFFSET,.2,.1]), [.05,.5,.95], axis=0).tolist())
    return model, diagnostics


def interval(draws):
    return np.quantile(draws,[.05,.5,.95],axis=0)


def bands(job, n=4096):
    root = WORK / job
    p, lw, run, index, stats = pooled(root)
    if not np.array_equal(index, np.arange(len(p))):
        raise ValueError("Store the full model as its own trial")
    rng = np.random.default_rng(41372)
    arrays, calibration = {}, {}
    intervals = {arm:{key:quantile(row,np.exp(lw[:,i])).tolist() for key,row in zip(NAMES,p.T)}
                 for i,arm in enumerate(ARMS)}
    for b in "GSM":
        data = measure(b)
        a,h = operators(data, {"G":300, "S":150, "M":55}[b])
        raw = spectra(root,b)
        with np.load(WORK / f"opt{b}1" / "optics.npz") as f:
            ratios = f["ratios"]
        for k, arm in enumerate(ARMS):
            if b != "G" and b not in arm:
                continue
            name = b+"_"+arm
            pred = sample_model(rng,p,raw,ratios,lw[:,k],b,n)
            model, diag = fitted_draws(rng,pred,data,b,arm.startswith("N"))
            arrays[name+"_native"] = interval(model)
            arrays[name+"_mean"] = interval((a @ model.T).T)
            calibration[name] = diag
            if b == "G":
                # Forecast at the planned validation support, independent epoch nuisance.
                pred = sample_model(rng,p,raw,ratios,lw[:,k],b,n,validation=True)
                mu, _ = fitted_draws(rng,pred,data,b,True,validation=True)
                hf = (h @ mu.T).T
                arrays["forecast_"+arm] = interval(mu)
                arrays["detail_"+arm] = interval(hf)
                if k == 0:
                    noise = rng.normal(size=mu.shape) @ cholesky(data["covariance"],lower=True).T
                arrays["noisy_"+arm] = interval(mu+noise)
                arrays["noisy_detail_"+arm] = interval((h @ (mu+noise).T).T)
                arrays["rms_"+arm] = interval(np.sqrt((hf**2).mean(1)))
            print(name, np.round(np.array(diag)[:,1,:],3))
    np.savez(OUT / "bands.npz", **arrays)
    save(OUT / "fit.json", dict(arms=ARMS, full=stats, posterior=intervals,
          calibration=calibration, draws=n, seed=41372, sha256=digest(OUT / "bands.npz")))


def factors(main, omit):
    p, logw, _, _, full = pooled(WORK/main)
    summary = {}
    for gas in GASES[:5]:
        _, ow, _, _, out = pooled(WORK/omit,gas)
        logbf = np.array(full["z"])-out["z"]
        runs = np.array(full["z_runs"])-out["z_runs"]
        d = logbf[1::2]-logbf[::2]
        dr = runs[:,1::2]-runs[:,::2]
        delta = np.diff(dr, axis=1)
        # Use the larger of replicate dispersion and the paired importance influence scale.
        def uncertainty(estimates, transform):
            rep = np.std(estimates,axis=0,ddof=1)/np.sqrt(len(estimates))
            v = sum(np.sum((np.exp(w) @ transform.T)**2, axis=0) for w in (logw,ow))
            return np.maximum(rep,np.sqrt(v)).tolist()
        eye = np.eye(6)
        contrast = eye[1::2]-eye[::2]
        delta_mat = np.diff(contrast, axis=0)
        info = dict(omission=out, logbf=logbf.tolist(), runs=runs.tolist(),
                    se=uncertainty(runs,eye), change=d.tolist(),
                    change_se=uncertainty(dr,contrast), wide=np.diff(d).tolist(),
                    wide_se=uncertainty(delta,delta_mat))
        print(gas, np.round(logbf,3), np.round(d,3), np.round(info["change_se"],3),out["support"])
        summary[gas] = info
    save(OUT / "gas.json", dict(arms=ARMS, full=full, gas=summary))


if __name__ == "__main__":
    if sys.argv[1] == "bands":
        bands(sys.argv[2])
    elif sys.argv[1] == "factors":
        factors(*sys.argv[2:])
    else:
        raise ValueError("Choose bands or factors")
