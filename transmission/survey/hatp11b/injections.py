"""Blinded simulation families on the training cadence and column masks."""
import numpy as np
from scipy import sparse
from scipy.linalg import cholesky
from atmosphere import START, GASES, illuminate
from contrast import operators, displacement, push, Normal
from likelihood import measure, OFFSET
from trial import WORK, read, digest

NULLS = ("flat", "minus8", "plus8", "spot", "wave")
STRENGTHS = {"weak": 2.5, "minimum": 5., "strong": 8.}
EXTRA = ("physical", "haze", "gradient", "wider", "variable", "methane",
         "correlated", "facula", "chord", "bootstrap", "broad", "narrow",
         *("omit"+g for g in GASES[:5]))


def fixtures(b, version=1):
    folder = WORK / f"fixture{b}{version}"
    if digest(folder / "cases.npz") != read(folder / "fixture.json")["sha256"]:
        raise ValueError("Changed physical fixture")
    with np.load(folder / "cases.npz") as f:
        return dict(f)


def illuminate_many(planet, ratios, f):
    t = START[9]
    # For a fixed temperature contrast only the denominator varies with coverage.
    x = illuminate(planet, ratios, t, 0., np)
    unit = illuminate(np.vstack([np.ones(planet.shape[1]), np.zeros_like(planet[1:])]),
                      ratios, t, 1., np)
    minus = 1./unit[0]-1.
    deriv = -unit[1:]/unit[0]**2
    denom = 1.+f[:,None]*minus
    y = x[0]/denom
    return np.concatenate([y[:,None], (x[None,1:]-f[:,None,None]*deriv*y[:,None])/denom[:,None]], axis=1)


class Pairs:
    def __init__(self):
        self.data = {b:measure(b) for b in "GS"}
        self.spectra = {b:fixtures(b) for b in "GS"}
        self.factors = {b:cholesky(d["covariance"], lower=True) for b,d in self.data.items()}
        g = self.data["G"]
        self.a, self.h = operators(g)
        self.labels = self.a.tocsc().indices
        self.metric = Normal(self.h @ g["covariance"] @ self.h.T)
        self.offsets = {b:np.eye(d["det"].max())[d["det"]-1] for b,d in self.data.items()}

    def coarse(self, x):
        y = (self.a @ x.reshape(-1, x.shape[-1]).T).T[:, self.labels]
        return y.reshape(x.shape)

    def draw(self, b, case, second, f):
        fx = self.spectra[b]
        template = case if case in fx and (case != "variable" or second) else "reference"
        planet = fx[template].copy()
        if case == "spot":
            planet[0] = 3200.
            planet[1:] = 0.
        x = illuminate_many(planet, fx["colors"], f)
        if case == "chord":
            x[:, 0] *= 1.-.08*(1.-fx["colors"][0,2])
        if case == "facula":
            x[:, 0] /= 1.+.05*(1.-fx["colors"][0,4])
        if b == "S":
            return x
        if case in ("flat", "wave"):
            x = self.coarse(x)
            if case == "wave":
                to, src = displacement(self.data[b], 1 if second else -1)
                x[:, :, to] = x[:, :, src]
            return x
        if case in STRENGTHS or case in ("minus8", "plus8", "bootstrap", "broad", "narrow"):
            coarse = self.coarse(x)
            fine = x-coarse
            norm = np.linalg.norm(self.metric.whiten((self.h @ x[:,0].T).T), axis=1)
            fine *= (STRENGTHS.get(case, 5.)/norm)[:,None,None]
            if second and case in ("minus8", "plus8"):
                to, src = displacement(self.data["G"], -8 if case == "minus8" else 8)
                displaced = np.zeros_like(fine)
                displaced[:, :, to] = fine[:, :, src]
                fine = displaced-self.coarse(displaced)
            x = coarse+fine
        return x

    def noise(self, b, rng, n, bootstrap):
        if not bootstrap or b != "G":
            return rng.standard_normal((n, len(self.factors[b]))) @ self.factors[b].T
        draws = []
        for det, scale in (("nrs1",1.03), ("nrs2",1.09)):
            with np.load(WORK / "depthG11" / (det+".npz")) as f:
                # 50 G1 integrations per moving block, approximately 180 s.
                blocks = np.add.reduceat(f["influence"], np.arange(0, len(f["influence"]), 50), axis=0)
            counts = rng.multinomial(len(blocks), np.full(len(blocks), 1./len(blocks)), size=n)
            draws.append(scale*(counts-1.) @ blocks)
        return np.column_stack(draws)

    def sample(self, seed, case, n, noisy=True):
        names = (*NULLS, *STRENGTHS, *EXTRA)
        rng = np.random.default_rng(np.random.SeedSequence([seed, names.index(case)]))
        values = []
        for j,b in enumerate("GSG"):
            f = np.full(n, START[10 if b == "G" else 11])
            if noisy and (j == 2 or case == "spot"):
                f = rng.uniform(0., .2, n)
            if j == 2 and case == "correlated":
                f = np.clip(START[10]+rng.normal(0., .01, n), 0., .2)
            x = self.draw(b, case, j == 2, f)
            y = x[:,0].copy()
            if noisy:
                design = self.offsets[b]
                offsets, shift, lsf = rng.normal(size=(3,n,design.shape[1]))
                if case in ("broad", "narrow"):
                    lsf += 1. if case == "broad" else -1.
                y += OFFSET*(offsets @ design.T)+(shift @ design.T)*x[:,1]+(lsf @ design.T)*x[:,2]
                y += self.noise(b, rng, n, case == "bootstrap")
            values.append(y)
        return values
