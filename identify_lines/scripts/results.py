"""Join the English assessments to Table 4 and the frozen prediction scores."""

from pathlib import Path

import numpy as np
import pandas as pd

from explore import GROUP

ROOT = Path("mceg/evidence")
SITES = ["order", "target"]
KEY = SITES + ["prediction"]


def stack(pattern):
    return pd.concat([pd.read_csv(f).assign(source_file=f.name)
                      for f in sorted(ROOT.glob(pattern))], ignore_index=True)


def wide(frame, cols, keys=KEY):
    out = frame.pivot(index=keys, columns="component", values=cols)
    out.columns = [f"{name}_{c}" for name, c in out.columns]
    return out


def scores():
    # The alternate set is used here only for the extra Table 4 site in m106.
    def select(d):
        return d[~d.source_file.str.contains("Spin|Weak|New|Nearby") | (d.order == 106)]
    trans = pd.concat([pd.read_csv(ROOT/"transitions.csv"),
                       pd.read_csv(ROOT/"neighbor_lines.csv").query("order == 106")])
    trans["pair"] = trans.u.astype(str)+"<-"+trans.l.astype(str)
    pairs = trans.groupby(KEY, sort=False).pair.agg(" ".join).rename("pairs")
    d = select(stack("pin*_fixed.csv")).merge(pairs.reset_index(), on=KEY)
    control = select(stack("pin*_orth.csv"))
    marginal = d[d["mode"] == "marginal"]
    merged = marginal.merge(control, on=KEY+["component"], validate="one_to_one")
    assert len(merged) == len(marginal) == 2*len(pairs)
    np.testing.assert_allclose(merged.joint, merged.fixed, atol=1.e-5)
    crowd = select(stack("crowd*.csv"))
    t6 = select(stack("t6pin*_scores.csv"))
    visits = stack("night*.csv")
    visits = select(visits[visits.source.str.startswith("pin") | visits.source.eq("s90")])
    sulfide = pd.read_csv(ROOT/"s90_scores.csv").query("ppm == 25").copy()
    sulfide = sulfide.rename(columns={"fixed": "joint", "direct": "joint_direct"})
    ids = pd.read_csv(ROOT/"ayt.csv").query("S > 1.e-23 and abs(nu - 5047.143) < .001")
    assert len(ids) == 2
    sulfide["pairs"] = " ".join(f"{r.u}<-{r.l}" for r in ids.itertuples())
    sulfide["prediction"] = "ppm25"
    d = pd.concat([d, sulfide.assign(source_file="s90_scores.csv")], ignore_index=True)
    info = d.drop_duplicates(KEY).set_index(KEY)[["pairs", "source_file"]]
    result = info.join([
        wide(d[d["mode"] == "marginal"], ["joint", "joint_direct", "increment"]),
        wide(d[d["mode"] == "clear"], ["joint"]).add_prefix("clear_"),
        wide(crowd[crowd.scale == 1], ["fixed"]).add_prefix("crowded_"),
        wide(visits, ["positive", "sky_stationary"]),
        t6.pivot(index=KEY, columns="teff", values="fixed").add_prefix("T6_"),
    ]).reset_index()
    assert not result.duplicated(SITES).any()
    return result


if __name__ == "__main__":
    table = pd.read_csv("table4.csv").rename(columns={"A": "flag_A", "B": "flag_B", "T6": "flag_T6"})
    table["target"] = table.rest_um.replace(GROUP)
    table["region"] = pd.factorize(table.target)[0]+1
    table["count_once"] = ~table.region.duplicated()
    notes = pd.read_csv("assessment.csv")
    assert set(table.target) == set(notes.target)
    summary = scores()
    table = table.merge(notes, validate="many_to_one").merge(summary, on=SITES, how="left",
                                                            validate="many_to_one")
    flags = pd.read_csv(ROOT/"signs.csv").rename(columns={"target": "rest_um"})
    flags = wide(flags, ["pixels", "raw"], ["order", "rest_um"])
    coverage = pd.read_csv(ROOT/"coverage.csv")
    field = wide(coverage, ["truncated", "edge_nm"], ["order", "rest_um"])
    table = table.join(flags, on=["order", "rest_um"]).join(field, on=["order", "rest_um"])
    assert (len(table), table.rest_um.nunique(), table.count_once.sum()) == (45, 44, 40)
    assert table.loc[table.assessment != "unresolved", ["joint_A", "joint_B"]].notna().all().all()
    assert table.loc[table.assessment == "supported", ["joint_A", "joint_B",
                    "joint_direct_A", "joint_direct_B", "crowded_fixed_A", "crowded_fixed_B"]].gt(0).all().all()
    table.to_csv("identifications.csv", index=False, float_format="%.9g")
    summary.to_csv("predictions.csv", index=False, float_format="%.9g")
    print(table[table.count_once].assessment.value_counts())
