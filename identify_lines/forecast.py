"""Choose water corrections from line data, then test the unlisted predictions."""

from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from catalog import water
from check_atlas import C, read_order
from family import SITES, followup
from joint import sky_modes, marginalize
from model import Order
from telluric import VMR, column_templates, parameters

EVIDENCE = Path("mceg/evidence")


def plans(orders):
    net = pd.read_csv(EVIDENCE/"network.csv", index_col="level")
    ladder = pd.read_csv(EVIDENCE/"ladder.csv", index_col="level")
    ids = set(ladder.index[ladder.test]) | set(net.index[net.delta.abs().between(.1, 1.)])
    table = pd.read_csv("table4.csv").rest_um.values
    previous = [s for d in (SITES, followup()) for group in d.values() for s in group]
    tested = {i for s in previous for i in s[1:]}
    reserved = np.r_[table, [s[0] for s in previous], pd.read_csv(EVIDENCE/"head_check.csv").center,
                     pd.read_csv(EVIDENCE/"pilot_linked.csv").rest,
                     pd.read_csv(EVIDENCE/"kprior_linked.csv").rest,
                     1.5900, 1.5699, 1.6163, 1.6264, 1e4/4230.755746, 1e4/4203.295750]
    frames = []
    for file in sorted(Path("data").glob("water??.npz")):
        d = water(int(file.stem[-2:]), 2.e-24)
        frames.append(d[d.u.isin(ids) | d.l.isin(ids)])
    lines = pd.concat(frames, ignore_index=True).sort_values("S", ascending=False)
    lines["rest"] = 1e4/lines.nu
    for m in orders:
        # Use the wavelengths and order RV only. Drop edge regions and keep
        # a single center per resolution group without overlapping test cores.
        w, *_, rv = read_order("A", m)
        in_order = lines[lines.rest.between((w[0]+.001)/(1+rv/C), (w[-1]-.001)/(1+rv/C))]
        centers = []
        for r in in_order.itertuples():
            if any(abs(C*(r.rest/t-1)) < 105 for t in centers):
                continue
            centers.append(r.rest)
            v = C*(in_order.rest/r.rest-1)
            group = in_order[abs(v) < 55]
            levels = sorted(ids & (set(group.u) | set(group.l)))
            # For the same set of anomalous levels compare the two predictions,
            # including small W2024 offsets when the ladder alone flagged a level.
            role = ("table" if min(abs(C*(r.rest/table-1))) <= 55 else
                    "reserved" if min(abs(C*(r.rest/reserved-1))) <= 110 else "outside")
            for level in levels:
                hit = group[(group.u == level) | (group.l == level)].iloc[0]
                yield dict(order=m, target=r.rest, role=role, prior_level=bool(tested.intersection(levels)),
                           level=level, u=hit.u, l=hit.l, nu=hit.nu, S=hit.S,
                           ladder=ladder.delta.get(level) if level in ladder.index and ladder.test[level] else None,
                           W2024=net.delta.get(level), status=net.status.get(level))


def tests(plan):
    atmosphere = np.load("data/hitran/standard_atmosphere.npz")
    params = [parameters(name, atmosphere) for name in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as z:
        bvc = np.loadtxt(z.open("each_epoch_spectra/BVCs.txt"))
    for m, group in plan.groupby("order"):
        targets = np.sort(group.target.unique())
        # Fit at most five reserved regions together so short orders retain
        # enough controls. Every Table 4 feature remains masked in every fit.
        folds = (len(targets)+4)//5
        for k in range(folds):
            centers = targets[k::folds]
            models = [Order(c, m, centers) for c in "AB"]
            for t in centers:
                d = group[group.target == t].set_index("level")
                sky = (*column_templates(t, params), bvc)
                for model in models:
                    mask = model.mask(t)
                    if mask.sum() < 8:
                        continue
                    transmission, modes = sky_modes(model, t, *sky)
                    trans = marginalize(model, mask, modes)
                    for source in ("ladder", "W2024"):
                        shifts = d[source].dropna()
                        if shifts.empty:
                            continue
                        g = trans(model.level_response(shifts.to_dict()))
                        opposite = trans(model.level_response((-shifts).to_dict()))
                        y = trans(model.y-model.ref)
                        direct = trans(model.y-model.direct)
                        yield dict(order=m, target=t, role=d.role.iloc[0], prior_level=d.prior_level.iloc[0],
                            component=model.component, method=source, levels=" ".join(map(str, shifts.index)),
                            pixels=mask.sum(), clear=np.mean(transmission[mask] >= .85),
                            fixed=g @ (2*y-g), direct=g @ (2*direct-g), sensitivity=np.linalg.norm(g),
                            opposite=opposite @ (2*y-opposite))
            print(m, k+1, folds, flush=True)


if __name__ == "__main__":
    prefix, *orders = sys.argv[1:]
    if orders:
        d = pd.DataFrame(plans(list(map(int, orders))))
        d.to_csv(prefix+"_plan.csv", index=False, float_format="%.12g")
        print(d.groupby("role").size())
    else:
        d = pd.read_csv(EVIDENCE/(prefix+"_plan.csv"))
        pd.DataFrame(tests(d)).to_csv(prefix+"_predictions.csv", index=False, float_format="%.12g")
