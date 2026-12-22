"""Fetch the first Table A1 standard using the same compact extraction."""

from standard_nods import Path, extract, np, pd, re, sha256, standards, subprocess


if __name__=="__main__":
    r,_,_ = next(standards())
    a = pd.read_csv("mceg/evidence/a1_groups.csv")
    assert r.atlas_index==0 and a.loc[0,"standard"]==a.loc[1,"standard"]=="HIP 41373"
    name = "SDCH_20180421_0041"
    r = r._replace(standard="HIP 41373",standard_id=41)
    data = pd.read_csv("data/reduced_log.csv",low_memory=False).set_index("FILENAME")
    row = data.loc[name+".fits"]
    url = row.FILE_URL
    assert row.OBJNAME_super==r.standard
    assert re.fullmatch(r"https://utexas\.box\.com/shared/static/[a-z0-9]+\.gz",url)
    out = Path("data/nods")/(name+".npz")
    if not out.exists():
        raw = subprocess.check_output(["curl","-L","--proto","=https","--fail","--silent",
                                       "--show-error","--max-time","180",url])
        arrays = extract(raw,name,r)
        with out.open("xb") as f:
            np.savez_compressed(f,sha=sha256(raw).hexdigest(),size=len(raw),url=url,**arrays)
