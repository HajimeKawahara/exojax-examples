"""Acquire supplementary HITRAN lines for forecasts outside G395H."""
import json
import os
from pathlib import Path
import requests
from trial import digest

files = {"CO2minor":"8,9,10", "NH3":"45", "H2S":"81", "SO2":"42"}
ranges = {"short":(3300.,9300.),"long":(760.,2100.)}

if __name__=="__main__":
    out = Path(os.environ["MCEG_RESULT"])
    records = {}
    for gas,ids in files.items():
        for band,(lo,hi) in ranges.items():
            url = "https://hitran.org/lbl/api"
            r = requests.get(url,params=dict(iso_ids_list=ids,numin=lo,numax=hi),timeout=180)
            r.raise_for_status()
            lines = r.content.splitlines()
            assert len(r.content)<80_000_000 and all(len(x)==160 for x in lines)
            assert lines or (band=="short" and gas=="SO2")
            path = out.with_name(band+gas+".par")
            path.write_bytes(r.content)
            records[path.name] = dict(url=r.url,sha256=digest(path),lines=len(lines))
            print(path.name,len(lines),len(r.content),flush=True)
    out.with_name("sources.json").write_text(json.dumps(records,indent=2))
    out.write_text(json.dumps(dict(summary="HITRAN supplementary lines acquired. Use the standard ExoJAX reader.",
        metrics=dict(lines=dict(value=sum(a["lines"] for a in records.values()),unit="lines")))))
