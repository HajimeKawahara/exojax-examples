"""Select paired old CRIRES pointings and the associated K-band flats."""

from pathlib import Path

from astropy.io.votable import parse_single_table
import pandas as pd

D = Path("data/old_crires")


def selection():
    d = pd.read_csv("data/crires_public.csv").query("filter_path=='Ks'").sort_values("date_obs")
    assert d.dp_id.is_unique and d.dp_type.eq("OBJECT").all()
    d["visit"] = d.tpl_start.str[:10]
    seeing = d.groupby("tpl_start").tel_ambi_fwhm_start.transform("median")
    best = d.assign(seeing=seeing).sort_values(["seeing","tpl_start"]).drop_duplicates("visit")
    first = d.groupby("prog_id").head(1)
    d["sample"] = d.tpl_start.isin(pd.concat([best,first]).tpl_start)&(d.tpl_expno<=2)
    d["pair"] = d.groupby(["tpl_start",(d.tpl_expno-1)//2]).ngroup()
    rows = []
    for visit,group in d.groupby("visit"):
        path = D/(visit+"_Master.xml")
        ref = parse_single_table(path).to_table().to_pandas()
        source = ref.iloc[0].access_url
        assert source in group.access_url.to_list()
        for r in ref[ref.eso_category=="CAL_FLAT"].head(3).itertuples():
            rows.append(dict(visit=visit,query=source,dp_id=r.access_url.split("/")[-1],
                             access_url=r.access_url,bytes=r.content_length))
    flats = pd.DataFrame(rows)
    assert flats.groupby("visit").size().eq(3).all()
    d = d[["visit","prog_id","dp_id","pair","tpl_start","tpl_expno","tel_ambi_fwhm_start",
           "tel_airm_start","mjd_obs","access_url","sample"]]
    return d,flats


if __name__=="__main__":
    d,flats = selection()
    a = d[d["sample"]]
    assert a.groupby("pair").size().eq(2).all()
    d.to_csv("classic_science.csv",index=False)
    flats.to_csv("classic_flats.csv",index=False)
    print(len(d),len(a),a.visit.nunique(),flats.dp_id.nunique())
