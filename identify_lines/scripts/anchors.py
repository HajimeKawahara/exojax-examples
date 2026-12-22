"""Predict complete upper and lower term changes for named water line pairs."""

from functools import cache
from pathlib import Path

import numpy as np
import pandas as pd

from catalog import states

EVIDENCE = Path("mceg/evidence")


@cache
def groups():
    sites, definitions = {}, {}
    z = states()["pok"]
    for row in pd.read_csv("anchors.csv", keep_default_na=False).itertuples():
        upper, lower = [tuple(map(int, s.split())) for s in (row.upper, row.lower)]
        site = (row.target, *upper, *lower)
        assert len(upper) == len(lower) and len(set(site)) == len(site)
        for u, l in zip(upper, lower):
            assert abs(1.e4/(z[u]-z[l])/row.target-1)*299792.458 < 55.
        sites.setdefault(row.order, []).append(site)
        definitions[site] = (upper, row.alternative)
    return sites, definitions


@cache
def shifts():
    net = pd.read_csv(EVIDENCE/"network.csv", index_col="level")
    rev = pd.read_csv(EVIDENCE/"revisions.csv", index_col="level")
    trend = pd.read_csv(EVIDENCE/"ladder.csv", index_col="level").delta
    # Hold the 642.64077 cm^-1 difference and the two virtual splittings fixed.
    # Only the J=14 ortho energy comes from an interpolated rotational trend.
    e = states()["pok"]
    a = e[203836]+trend[203836]
    b = a+642.64077
    terms = {203836: a, 192707: a-.000256, 221775: b, 209863: b-.000706}
    link = {k: value-e[k] for k, value in terms.items()}
    return net.delta, dict(trend=trend, F2025=rev.delta, link642=link)


def predict(site):
    upper, kind = groups()[1][site]
    net, alternatives = shifts()
    w = {i: net[i] for i in site[1:]}
    yield "endpoints", w
    if kind == "UCL":
        adopted = pd.read_csv(EVIDENCE/"ucl.csv", index_col="level").adopted_delta
        yield kind, {i: adopted[i] for i in w}
    elif kind:
        proposal = {i: alternatives[kind][i] for i in upper}
        assert np.isfinite(list(proposal.values())).all()
        yield kind, w | proposal
