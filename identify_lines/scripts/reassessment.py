"""Publish the reviewed regional interpretation with its original membership."""

from pathlib import Path

import pandas as pd

E = Path("mceg/evidence")


def reassess():
    table = pd.read_csv("table4.csv")
    d = pd.read_csv(E/"identifications.csv")
    assert d[["order","rest_um"]].equals(table[["order","rest_um"]])
    assert len(d)==45 and d.rest_um.nunique()==44
    assert (d.count_once==~d.region.duplicated()).all()
    first = d[d.count_once].set_index("region")
    assert first.index.tolist()==list(range(1,41))
    first["initial"] = first.assessment
    first["in_followup"] = first.initial=="unresolved"
    search = pd.read_csv(E/"open.csv").set_index("region")
    assert first[first.in_followup][["order","target"]].equals(search[["order","target"]])
    assert len(search)==18
    first["evidence"] = first.source_file.str.removesuffix(".csv")
    changes = pd.read_csv("followup_assessment.csv",keep_default_na=False).set_index("region")
    assert changes.index.is_unique and set(search.index)<=set(changes.index)<=set(first.index)
    first.loc[changes.index,changes.columns] = changes
    for key in ("order","rest_um"):
        first[key] = d.groupby("region")[key].apply(
            lambda a:" ".join(f"{x:.5f}" if key=="rest_um" else str(x) for x in a.unique()))
    for names in first.evidence:
        for item in names.split():
            assert (E/(item+".csv")).stat().st_size>0,item
    assert first.assessment.isin(["supported","provisional","hypothesis","instrumental","unresolved"]).all()
    keys = ["order","rest_um","target","flag_A","flag_B","flag_T6","initial","in_followup",
            "assessment","candidate","pairs","qualification","evidence"]
    review = pd.read_csv("regional_review.csv").set_index("region")
    assert review.index.equals(first.index) and review.notna().all().all()
    return first[keys].join(review,validate="1:1")


if __name__=="__main__":
    d = reassess()
    d.to_csv("reassessment.csv")
    with open("regions.md","w") as f:
        print("# Evidence for all 40 regions\n",file=f)
        print("Wavelengths are in vacuum. Gains compare fits on a given window. "
              "The [atlas rows](identifications.csv) preserve the component flags and baseline scores. "
              "An unresolved row names the alternative tested, without assigning it. "
              "The [regional CSV](reassessment.csv) includes transition IDs and the initial status.\n",file=f)
        for i,r in d.iterrows():
            print(f"## {i} · {r.rest_um} µm · {r.assessment}\n",file=f)
            print(f"**{r.candidate}** · order {r.order}\n",file=f)
            if pd.notna(r.pairs) and r.pairs:
                print("Transitions, upper ← lower",r.pairs.replace("<-","←").replace(" ",", "),"\n",file=f)
            for label,v in [("Evidence",r.support),("Counterevidence",r.counterevidence),
                            ("Limitations",r.limitations),("Needed observation",r.needed_observation)]:
                print(f"- **{label}**  {v}",file=f)
            print("\n"+" · ".join(f"[{k}]({k}.csv)" for k in r.evidence.split())+"\n",file=f)
    open_set = d[d.in_followup]
    print(pd.crosstab(d.initial,d.assessment).to_string())
    with open("open_review.md","w") as f:
        print("# Follow-up of the 18 open regions\n",file=f)
        print("The [regional table](reassessment.csv) covers all 40 regions. The original "
              "[atlas assessment](identifications.csv) retains the 45 published rows. "
              "A status applies to the stated contribution. Other absorption can remain. "
              "The [non-water survey](expanded_matrix.csv) records coverage and the "
              "[abundance tests](expanded_best.csv) give the strongest screened alternatives. "
              "A high rank alone does not identify a line.\n",file=f)
        print("| Region | Vacuum µm | Status | Interpretation | Evidence |",file=f)
        print("|---:|---:|---|---|---|",file=f)
        for i,r in open_set.iterrows():
            links = " · ".join(f"[{k}]({k}.csv)" for k in r.evidence.split())
            print(f"| {i} | {r.rest_um} | {r.assessment} | **{r.candidate}**. {r.qualification} | {links} |",file=f)
        print("\nEach count uses the unit indicated in the table. Overlapping orders, "
              "different reductions of the same visit and the spectra entering the atlas "
              "are correlated. The comparison stars constrain model errors. "
              "The inferred level shifts do not establish absolute laboratory energies.",file=f)
