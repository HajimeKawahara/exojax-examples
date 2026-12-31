"""Vectorized mixture sampler with the ExoDepot shared-evidence accounting."""
import sys
import time
import methods.shared_evidence as shared
import numpy as np
from scipy.special import logsumexp
from nautilus import Sampler

from atmosphere import MODELS, NAMES, from_unit
from likelihood import ARMS
from surveyfit import gpu
from trial import WORK, OUT, save, read, digest

sys.path.insert(0, next(iter(shared.__path__)))
from integrals import split


def stellar_terms(p, terms):
    """Add proposal components for the three exploratory stellar priors."""
    t = p[:,9:10]
    f = p[:,10:]
    triangular = (2.*(1500.-t)/1300.)*np.cumprod(2.*(1.-f/.2),axis=1).repeat(2,axis=1)
    with np.errstate(divide="ignore"):
        return np.column_stack([terms, terms+np.log(1.3*(t<=1200.)),
                                terms+np.log((.2/.15)*(f[:,:1]<=.15)), terms+np.log(triangular)])


def check_stellar():
    """Recover the original reweighting from independent proposal expressions."""
    expected = read(WORK / "stellarStress1/stellar.json")["tests"]
    errors = {}
    for job in ("refMain1", "refOmit1"):
        root = WORK / job
        meta = read(root / "replay.json")
        if digest(root / "mass.npz")!=meta["files"]["mass.npz"]:
            raise ValueError("Altered quadrature")
        with np.load(root / "mass.npz") as v:
            mass = stellar_terms(v["p"],v["logl"]) + v["base"][:,None]
        for name,slot in meta["slots"].items():
            g=slot["model"]
            ans = logsumexp(mass[slot["start"]:slot["end"]],axis=0)
            k = int(slot["job"] in ("main2","omit2a"))
            ref = slot["z"]+sum((expected[t][g]["z_runs"][k] for t in
                                ("temperature","coverage","triangular")),[])
            errors[name] = float(np.max(abs(ans-ref)))
    if len(errors)!=12 or max(errors.values())>1.e-7:
        raise ArithmeticError(errors)
    save(OUT/"check.json",dict(maximum_nat=max(errors.values()),by_run=errors))


def integrate(seed, live, goal, thin, balance, *models):
    start = time.monotonic()
    if balance.startswith("sens"):
        from companion import setup
        solve, labels, previous = setup(int(thin), balance)
    elif balance.startswith("stellarStress"):
        forward = gpu(int(thin), 8)
        def solve(p):
            return stellar_terms(p,forward(p))
        prior = read(WORK / balance / "stellar.json")["tests"]
        cases = ("temperature","coverage","triangular")
        labels = [*ARMS, *(k+"_"+a for k in cases for a in ARMS)]
        stats = read(WORK / "gas1/gas.json")
        nominal = {"all":stats["full"], **{g:r["omission"] for g,r in stats["gas"].items()}}
        previous = {g:dict(z=m["z"]+sum((prior[k][g]["z"] for k in cases),[]))
                    for g,m in nominal.items()}
    else:
        solve, labels, previous = gpu(int(thin), 8), ARMS, None
    result = {}
    for omit in models or MODELS:
        n = len(NAMES)-int(omit != "all")
        if previous is not None:
            base = previous[omit]["z"]
        elif balance.startswith("pilot"):
            base = read(WORK / balance / "pilot.json")["z"]
        else:
            guide = read(WORK / balance / "samples.json")
            base = guide[omit if omit in guide else "all"]["z"]
        shifts = -np.array(base)
        run_seed = int(seed)+MODELS.index(omit)
        count = 0

        def target(u):
            nonlocal count
            count += len(u)
            terms = solve(from_unit(u, omit))
            if count % 8192 == 0:
                print(omit, count, round(time.monotonic()-start, 1), np.round(terms.max(0), 2))
            return (logsumexp(terms+shifts, axis=1), *terms.T)

        print("Start", omit, run_seed, shifts)
        sampler = Sampler(lambda x:x, target, n_dim=n, n_live=int(live), n_batch=256, vectorized=True,
                          seed=run_seed, n_networks=2, resume=False)
        ok = sampler.run(f_live=.005, n_eff=int(goal), discard_exploration=True)
        if not ok or not sampler.explored or min(sampler.shell_n) <= 0:
            raise ArithmeticError("Incomplete exploration or shell")
        sampler.write(OUT / (omit+".h5"))
        x, w, lp, blobs = sampler.posterior(return_blobs=True)
        terms = np.column_stack([blobs[k] for k in blobs.dtype.names])
        estimate = split(terms, shifts, w, sampler.log_z)
        np.testing.assert_allclose(logsumexp(terms+shifts, axis=1), lp, atol=1.e-8, rtol=0.)
        log_base = w+sampler.log_z-lp
        np.testing.assert_allclose(log_base, np.repeat(sampler.shell_log_v-np.log(sampler.shell_n),
                                                       sampler.shell_n), atol=1.e-8, rtol=0.)
        file = OUT / (omit+".npz")
        np.savez(file, p=from_unit(x, omit), guide=terms, log_base=log_base)
        info = dict(z=estimate.log_z.tolist(), ess=estimate.ess.tolist(), peak=estimate.peak.tolist(),
                    n=len(x), calls=count, seed=run_seed, thin=int(thin), shifts=shifts.tolist(),
                    arms=labels, seconds=time.monotonic()-start, sha256=digest(file))
        print("Done", omit, count, len(x), np.round(estimate.log_z, 2),
              np.round(estimate.ess, 1), "peak", np.round(estimate.peak, 5), round(info["seconds"],1))
        save(OUT / (omit+".json"), info)
        result[omit] = info
    save(OUT / "samples.json", result)


if __name__ == "__main__":
    if sys.argv[1]=="check":
        check_stellar()
    else:
        integrate(*sys.argv[1:])
