"""Cross-match Table 4 of Furtenbacher et al. (2025) with W2024 and POKAZATEL."""

from pathlib import Path
import re
import subprocess

import numpy as np
import pandas as pd

from catalog import states, water


def offsets():
    text = subprocess.check_output(["pdftotext", "-layout", "data/furtenbacher2025.pdf", "-"],
                                   text=True)
    entry = re.compile(r"^ \((\d \d \d)\) \[(\d+ \d+ \d+)\]\s+(\d+ \d+\.\d+)\(\d+\)"
                       r"\s+(Deleted|\d+ \d+\.\d+\(\d+\))\s+(–?[.\d]+|–)", re.M)
    net = pd.read_csv("mceg/evidence/network.csv").set_index("labels")
    z = states()
    for vib, rot, old, new, delta in entry.findall(text):
        row = net.loc[vib+" "+rot]
        e = z["pok"][row.level]+row.delta
        assert abs(e-float(old.replace(" ", ""))) <= .51*10**-len(old.split(".")[1])
        d = np.nan if new == "Deleted" else float(delta.replace("–", "-"))
        if np.isfinite(d):
            value, error = new.split("(")
            assert abs(e+d-float(value.replace(" ", ""))) < .0001+.51*10**-len(value.split(".")[1])
            unc = int(error[:-1])*10**-len(value.split(".")[1])
        else:
            unc = np.nan
        yield dict(level=row.level, status=row.status, w24=row.delta, revision=d,
                   delta=row.delta+d, expanded=unc)


if __name__ == "__main__":
    d = pd.DataFrame(offsets()).set_index("level")
    assert len(d) == d.index.nunique() == 42 and d.delta.isna().sum() == 5
    ladder = pd.read_csv("mceg/evidence/ladder.csv", index_col="level")
    d["ladder"] = ladder.delta
    d.to_csv("revisions.csv", float_format="%.10g")
    frames = []
    for path in sorted(Path("data").glob("water??.npz")):
        lines = water(int(path.stem[-2:]), 1.e-24)
        sub = lines[lines.u.isin(d.index) | lines.l.isin(d.index)].copy()
        sub["level"] = np.where(sub.u.isin(d.index), sub.u, sub.l)
        frames.append(sub[["u", "l", "S", "nu", "level"]])
    out = pd.concat(frames).join(d, on="level")
    out["rest"] = 1.e4/out.nu
    out.sort_values("S", ascending=False).to_csv("revision_lines.csv", index=False,
                                                float_format="%.11g")
    print(len(out), len(out[out.delta.abs() >= .1]))
