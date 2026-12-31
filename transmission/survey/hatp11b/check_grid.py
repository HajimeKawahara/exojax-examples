"""Direct off-node, line, pressure and paired forecast checks on 18 physical states."""
import numpy as np
from scipy.special import logsumexp

from atmosphere import START, illuminate
from contrast import operators, Normal
from injections import fixtures, Pairs
from likelihood import likelihood, measure
from predict import geometry, joint_score
from trial import OUT, WORK, save, read


def main():
    ref = Pairs()
    g, s, y2 = ref.sample(11041053, "minimum", 1, False)
    states = [k for k in fixtures("G",4) if k != "colors"]
    projection = geometry(ref.data["G"], "H")
    results = {}
    predictions = {}
    logw = {}
    direct = {}
    for b in "GSM":
        design = measure(b)
        direct[b] = read(WORK / f"fixture{b}1/fixture.json")["direct"]
        if b != "M":
            design["y"] = g[0] if b == "G" else s[0]
            ll, args = likelihood(b, design, xp=np)
        a, h = operators(design, dict(G=300,S=150,M=55)[b])
        c = design["covariance"]
        avg = Normal(a @ c @ a.T)
        if b == "G":
            norm = Normal(h @ c @ h.T)
        spec = {}
        for version in (1,2,3,4):
            lib = fixtures(b, version)
            spectra = np.stack([lib[k] for k in states])
            mu = np.stack([illuminate(x, lib["colors"], START[9],
                            START[{"G":10,"S":11,"M":12}[b]], np) for x in spectra])
            spec[version] = mu[:,0]
            if b != "M":
                terms = np.stack([ll(x, args) for x in mu])
                if b == "G":
                    predictions[version] = (spectra, lib["colors"])
                    logw[version] = terms
                else:
                    logw[version] = np.column_stack((logw[version], logw[version]+terms))
        for key, i in [("T",1), ("frequency",2), ("layers",3)]:
            diff = spec[i]-spec[4]
            rms = np.sqrt(np.mean(diff**2, axis=1))
            w = avg.whiten((a @ diff.T).T)
            rec = dict(max_ppm=float(abs(diff).max()), rms_max_ppm=float(rms.max()),
                       means_norm_max=float(np.max(np.linalg.norm(w, axis=1))))
            if b == "G":
                rec["contrast_norm_max"] = float(np.max(np.linalg.norm(norm.whiten((h @ diff.T).T),axis=1)))
            results[b+"_"+key] = rec
            print(b, key, rec)
    delta = []
    for version in (1,2,3,4):
        spectra, colors = predictions[version]
        score = joint_score(y2[0], projection, spectra, np.full(len(states), START[9]),
                            colors, logw[version])
        delta.append(score["delta"][-1].tolist())
    change = abs(np.array(delta)[:,1]-delta[0][1]).max()
    passed = max(max(x) for x in direct.values()) < .02 and change <= .5
    print("S change", change, delta, passed)
    save(OUT / "grid.json", dict(states=states, direct=direct, differences=results,
                                  score_by_grid=delta, max_score_change=float(change), passed=bool(passed)))


if __name__ == "__main__":
    main()
