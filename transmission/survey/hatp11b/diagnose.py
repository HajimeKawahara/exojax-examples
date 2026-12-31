"""Forecast amplitudes, training residuals and a post-fit stellar prior sensitivity."""
import sys
import numpy as np
from scipy.special import logsumexp

from atmosphere import GASES
from contrast import operators, push, Normal
from likelihood import ARMS, measure
from posterior import pooled, spectra, sample_model, interval, quantile
from trial import WORK, OUT, read, save, digest


def residuals(y,cov,band):
    u = Normal(cov).whiten(y-band[1])
    return dict(n=len(u), sigma=float(np.median(np.sqrt(np.diag(cov)))),
                half_width=float(np.median((band[2]-band[0])*.5)),
                rms=float(np.sqrt(np.mean(u*u))), maximum=float(abs(u).max()), chi2=float(u@u))


def amplitudes(job, fits):
    """Use the same norm as the reference injection, before calibration and noise."""
    root = WORK/job
    p, w, _, _, _ = pooled(root)
    rng = np.random.default_rng(11041102)
    src = WORK/fits
    if digest(src/"bands.npz") != read(src/"fit.json")["sha256"]:
        raise ValueError("Altered intervals")
    results, amplitudes = {}, {}
    with np.load(src/"bands.npz") as bands:
        for b in "GSM":
            d = measure(b)
            a,h = operators(d,dict(G=300,S=150,M=55)[b])
            y,c = push(a,d["y"],d["covariance"])
            for k in ARMS:
                if b!="G" and b not in k:
                    continue
                name = b+"_"+k
                results[name] = residuals(y,c,bands[name+"_mean"])
                if b=="G" and k.startswith("N"):
                    results[name+"_native"] = residuals(d["y"],d["covariance"],bands[name+"_native"])
                if b=="G":
                    amplitudes[k] = dict(rms=bands["rms_"+k].tolist())
    with np.load(WORK/"design1/nominal.npz") as f:
        design = dict(f)
    with np.load(WORK/"planned1/response.npz") as f:
        colors = f["ratios"]
    _,h = operators(design)
    cov = h @ design["covariance"] @ h.T
    norm = Normal(cov)
    planet = spectra(root,"G")
    mean = {}
    for j,k in enumerate(ARMS):
        pred = sample_model(rng,p,planet,colors,w[:,j],"G",4096,validation=True)
        detail = norm.whiten((h @ pred[:,0].T).T)
        size = np.linalg.norm(detail,axis=1)
        mean[k] = detail.mean(0)
        amplitudes[k].update(norm=interval(size).tolist(), above_five=float(np.mean(size>=5.)),
                             mean_norm=float(np.linalg.norm(mean[k])))
        print(k,amplitudes[k])
    separation = {v:float(np.linalg.norm(mean[v]-mean[u])) for u,v in zip(ARMS[::2],ARMS[1::2])}
    print("Noise units between predictive means",separation)
    save(OUT/"detail.json",dict(residuals=results, seed=11041102, draws=4096, signal=amplitudes,
            median_noise_ppm=float(np.median(np.sqrt(np.diag(cov)))), separation=separation))


def reweight(p, logw, runs, case, stats):
    if case == "temperature":
        ratio = np.where(p[:,9] <= 1200., 1.3, 0.)[:,None]
    elif case == "coverage":
        ratio = np.where(p[:,10] <= .15, .2/.15, 0.)[:,None]
    elif case == "triangular":
        # Linear density falling to zero at each upper limit. Integrate unused epochs out.
        f = 2.*(1.-p[:,10:]/.2)
        t = 2.*(1500.-p[:,9])/1300.
        ratio = t[:,None]*np.cumprod(f,axis=1).repeat(2,axis=1)
    else:
        raise KeyError(case)
    with np.errstate(divide="ignore"):
        m = logw + np.log(ratio)
    z = logsumexp(m,axis=0)
    if not np.all(np.isfinite(z)):
        raise ValueError("No prior overlap")
    weights = np.exp(m-z)
    offsets = [logsumexp(m[runs==k],axis=0)-logsumexp(logw[runs==k],axis=0)
               for k in np.unique(runs)]
    out = dict(z=(stats["z"]+z).tolist(), z_runs=(np.array(stats["z_runs"])+offsets).tolist(),
               ess=(1./(weights**2).sum(0)).tolist(),peak=weights.max(0).tolist())
    if stats["model"] == "all":
        out["median"] = [[float(quantile(x,q)[1]) for x in p.T] for q in weights.T]
    return out


def stellar(main, omit):
    output = {k:{} for k in ("temperature","coverage","triangular")}
    for model in ("all",*GASES[:5]):
        p,w,runs,_,info = pooled(WORK/(main if model=="all" else omit),model)
        for case, table in output.items():
            table[model] = reweight(p,w,runs,case,info)
    save(OUT/"stellar.json",dict(arms=ARMS, tests=output, status="Exploratory after inspecting G1 fits"))


def overlap(job):
    """Integrate under the equal mixture of two proper predictive distributions."""
    def terms(d):
        t = np.tanh(.5*d)
        # Adding a multiple of p-q leaves either KL integral unchanged.
        return np.column_stack(((1.+t)*d-2.*t, -(1.-t)*d+2.*t, .5+.5*abs(t)))
    expected = [.6*np.log(4.),.6*np.log(4.),.8]
    np.testing.assert_allclose(terms(np.log([.25,4.])).mean(0),expected)
    np.testing.assert_allclose(terms(np.zeros(2)).mean(0),[0.,0.,.5])
    root = WORK/job
    meta = read(root/"risk.json")
    if digest(root/"simulated.npz") != meta["sha256"] or meta["generators"].keys() != {"NS","BS"}:
        raise ValueError("Use only the paired synthetic BS and NS forecasts")
    with np.load(root/"simulated.npz") as f:
        d = f["delta"][0,:,1]
    n = meta["n"]
    x = terms(d).reshape(2,n,-1)
    result = dict(scope="Synthetic BS and NS forecast overlap with equal source probabilities",
                  quantities=["KL(NS||BS)","KL(BS||NS)","optimal accuracy"],
                  estimates=x.mean((0,1)).tolist(),
                  simulation_se=np.sqrt(x.var(1,ddof=1).sum(0)/n/4.).tolist(),
                  signed_mean=[float(y.mean()) for y in np.split(d,2)],
                  count_per_source=n, exact_binary_check=expected)
    print(result)
    save(OUT/"overlap.json",result)


if __name__ == "__main__":
    {"detail":amplitudes, "stellar":stellar, "overlap":overlap}[sys.argv[1]](*sys.argv[2:])
