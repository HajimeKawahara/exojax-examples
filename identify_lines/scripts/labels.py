"""Test two pairs of levels with interchanged approximate quantum labels."""

from zipfile import ZipFile

import numpy as np
import pandas as pd

from anchors import EVIDENCE, groups, predict
from catalog import states, water
from joint import marginalize, sky_modes
from model import Order
from telluric import VMR, column_templates, parameters

# Locations of both transitions to a common lower level, or both candidate
# energies of a single strong transition when the upper levels overlap.
SITES = [(74, 2.4115886, 198257, 181125), (75, 2.376552, 198258, 181125),
         (105, 1.7097823, 198257, 181113), (106, 1.692096, 198258, 181113),
         (116, 1.55114, 198257, 227888), (117, 1.536481, 198258, 227888),
         (103, 1.742305, 351569, 320256), (109, 1.647165, 351569, 370397),
         (117, 1.53842, 351569, 370395), (118, 1.52484, 351569, 345423)]


def alternatives(model, u, l, net):
    e = states()["pok"]
    v = {198257: 198258, 198258: 198257, 351569: 351570}[u]
    assert " ".join(map(str, states()["labels"][u])) == net.at[v, "labels"]
    common = {l: net.at[l, "delta"]}
    if model.m == 103:
        # The weaker member overlaps the red lobe of the 642 cm^-1 hypothesis.
        common.update(dict(predict(groups()[0][103][0]))["link642"])
    if u == 351569:
        by_id = {i: net.at[i, "delta"] for i in (u, v)}
        by_label = {i: e[j]+by_id[j]-e[i] for i, j in [(u, v), (v, u)]}
        yield "base", model.level_response(common)
        for name, de in [("id", by_id), ("label", by_label)]:
            yield name, model.level_response(common | de)
    else:
        # Both lines exist 61 cm^-1 apart, usually in different orders.
        # At a fixed new position exchange the dipole factors A / nu^3.
        d = model.lines
        old = d[(d.u == u) & (d.l == l)]
        other = water(int((e[v]-e[l])//100))
        alt = other[(other.u == v) & (other.l == l)]
        assert len(old) == len(alt) == 1
        nu = e[u]-e[l]+net.at[u, "delta"]-net.at[l, "delta"]
        yield "base", np.zeros_like(model.y)
        for name, line in [("id", old), ("label", alt)]:
            a = (line.A*(nu/line.nu)**3).item()
            new = old.assign(nu=nu, A=a, el=e[l]+net.at[l, "delta"])
            yield name, model.response(model.absorption(new)-model.absorption(old))


if __name__ == "__main__":
    net = pd.read_csv(EVIDENCE/"network.csv", index_col="level")
    params = [parameters(k, np.load("data/hitran/standard_atmosphere.npz")) for k in VMR]
    with ZipFile("data/each_epoch_spectra.zip") as archive:
        bvc = np.loadtxt(archive.open("each_epoch_spectra/BVCs.txt"))
    rows = []
    for m, t, u, l in SITES:
        sky = (*column_templates(t, params), bvc)
        for c in "AB":
            model = Order(c, m, [s[1] for s in SITES])
            _, modes = sky_modes(model, t, *sky)
            transform = marginalize(model, model.mask(t), modes)
            for name, delta in alternatives(model, u, l, net):
                g = transform(delta)
                def gain(ref):
                    return g @ (2*transform(model.y-ref)-g)
                rows.append(dict(order=m, target=t, u=u, l=l, component=c, mapping=name,
                                 fixed=gain(model.ref), direct=gain(model.direct)))
        print(m, t, flush=True)
    pd.DataFrame(rows).to_csv("labels.csv", index=False, float_format="%.10g")
