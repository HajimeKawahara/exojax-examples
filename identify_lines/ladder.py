"""Leave one J out of local fits to POKAZATEL adopted minus calculated energies."""

import numpy as np
import pandas as pd

from catalog import states


def predict():
    z = states()
    ids = np.flatnonzero(z["marvel"] & (z["calc"] > 0) & (z["labels"] >= 0).all(1))
    labels = pd.DataFrame(z["labels"][ids], index=ids, columns="v1 v2 v3 J Ka Kc".split())
    labels["branch"] = labels.Kc + labels.Ka - labels.J
    residual = z["pok"] - z["calc"]
    for _, group in labels.groupby(["v1", "v2", "v3", "Ka", "branch"]):
        j = group.J.to_numpy()
        x = j*(j+1)
        for k, u in enumerate(group.index):
            use = (abs(j-j[k]) <= 6) & (j != j[k])
            if use.sum() < 5 or not j[use].min() < j[k] < j[use].max():
                continue
            # Theil-Sen slope and joint median intercept. Neither the held
            # level nor its spin partner at the same J enters the fit.
            neighbors = group.index[use].to_numpy()
            xx, yy = x[use]-x[k], residual[neighbors]
            a, b = np.where(xx[:, None] > xx)
            slope = np.median((yy[a]-yy[b])/(xx[a]-xx[b]))
            center = np.median(yy-slope*xx)
            scatter = 1.4826*np.median(abs(yy-slope*xx-center))
            yield dict(level=u, n=use.sum(), low=sum(xx < 0), high=sum(xx > 0),
                       residual=residual[u], prediction=center, delta=center-residual[u],
                       scatter=scatter, neighbors=" ".join(map(str, neighbors)))


if __name__ == "__main__":
    d = pd.DataFrame(predict())
    # W2024 is used for validation only.
    net = pd.read_csv("mceg/evidence/network.csv", index_col="level")
    d["w24"] = d.level.map(net.delta)
    d["status"] = d.level.map(net.status)
    d["interval"] = d.level.map((net.unc * net.factor).where(net.factor > 0))
    d["test"] = (d.scatter <= .05) & d.delta.abs().between(.1, 1.)
    d.to_csv("ladder.csv", index=False, float_format="%.10g")
    for flag, sub in d[(d.status == "exact") & (d.interval <= .01)].groupby("test"):
        err = abs(sub.delta-sub.w24)
        print(flag, len(sub), np.median(abs(sub.w24)), np.median(err),
              np.mean(err < abs(sub.w24)), np.sum(abs(sub.w24) > .1))
