"""Keep the two original science FITS members of each public RRISA L dwarf."""

import gzip
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
import json
from pathlib import Path
import sys
import tarfile

from astropy.io import fits
import pandas as pd

from rrisa import read

ROOT = Path("data/analogs")


def sample():
    d = pd.read_csv("data/rrisa.csv",low_memory=False)
    use = ((d.FACILITY=="Gemini South") & d.SP_TYPE.fillna("").str.match(r"L[0-9]")
           & ~d.NAME.str.contains("Luhman",na=False) & (d.SNRK_pix>=30))
    return d[use].sort_values("SNRK_pix",ascending=False).drop_duplicates("NAME")


def collect(r):
    # The download stays in memory. Only the reduced H and K products persist.
    blob = sys.stdin.buffer.read(160_000_000)
    assert 1_000_000<len(blob)<160_000_000
    path = ROOT/Path(r.FILENAME).with_suffix(".tar.gz")
    selected = BytesIO()
    with tarfile.open(fileobj=BytesIO(blob),mode="r:gz") as source, \
            gzip.GzipFile(fileobj=selected,mode="wb",mtime=0,compresslevel=3) as stream, \
            tarfile.open(fileobj=stream,mode="w") as dest:
        for band in "HK":
            name = r.FILENAME.replace("SDCH","SDC"+band).replace(".fits",".spec_a0v.fits")
            f = source.getmember(name)
            assert f.isfile() and 0<f.size<20_000_000
            item = tarfile.TarInfo(name)
            item.size = f.size
            dest.addfile(item,source.extractfile(f))
    ROOT.mkdir(exist_ok=True)
    with path.open("xb") as output:
        output.write(selected.getbuffer())
    with path.with_suffix(".json").open("x") as output:
        json.dump(dict(source=r.FILE_URL,archive_sha256=sha256(blob).hexdigest(),
                       archive_bytes=len(blob),subset_sha256=sha256(selected.getbuffer()).hexdigest()),output)
    print(r.FILENAME,len(blob),selected.tell(),flush=True)


def observation(path,r):
    # The log gives a sequence time. The reduced FITS starts at its first exposure.
    with tarfile.open(path) as z:
        with fits.open(BytesIO(z.extractfile(z.next()).read())) as hdus:
            head = hdus[0].header
    assert head["OBJECT"]==r.OBJNAME_super and head["PROGID"]==r.PROGID
    assert int(head["OBSDATE"])==r.CIVIL and int(r.FILES.split()[0])==r.FILENUMBER
    assert 0<=86400*(r.JD-head["JD-OBS"])<=len(r.FILES.split())*(r.EXPTIME+180)
    first = SimpleNamespace(FILENAME=r.FILENAME,FILENUMBER=r.FILENUMBER,JD=head["JD-OBS"])
    return first.JD,read(path,first)


def verify():
    for r in sample().itertuples():
        path = ROOT/Path(r.FILENAME).with_suffix(".tar.gz")
        meta = json.loads(path.with_suffix(".json").read_text())
        assert meta["source"]==r.FILE_URL and meta["subset_sha256"]==sha256(path.read_bytes()).hexdigest()
        start,((obj,std,num,date),s) = observation(path,r)
        assert obj==r.OBJNAME_super and s.shape==(46,9,2048)
        yield dict(name=r.NAME,spectral_type=r.SP_TYPE,file=path.name,object=obj,program=r.PROGID,
                   date=date,start_jd=start,log_jd=r.JD,bvc=r.BVC,rv=r.RV_VALUE,standard=std,standard_id=num,
                   snh=r.SNRH_pix,snk=r.SNRK_pix,bytes=path.stat().st_size,**meta)


if __name__=="__main__":
    if len(sys.argv)>1:
        record, = [r for r in sample().itertuples() if r.FILENAME==sys.argv[1]]
        collect(record)
    else:
        rows = pd.DataFrame(verify())
        assert len(rows)==19
        rows.to_csv("analog_archive.csv",index=False)
        print(len(rows),rows.archive_bytes.sum(),rows.bytes.sum())
