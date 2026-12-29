"""Collect public opacity inputs and preserve the checksums of local line lists."""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time
import requests
from trial import digest

HOME = Path.home()
ROOT = Path("work/db")
EXO = "https://www.exomol.com/db/"
PHX = "https://phoenix.astro.physik.uni-goettingen.de/data/HiResFITS/"
MOL = {
    "CO": "CO/12C-16O/Li2015",
    "13CO": "CO/13C-16O/Li2015",
    "C18O": "CO/12C-18O/Li2015",
    "H2O": "H2O/1H2-16O/POKAZATEL",
    "CO2": "CO2/12C-16O2/UCL-4000",
    "SO2": "SO2/32S-16O2/ExoAmes",
    "H2S": "H2S/1H2-32S/AYT2",
    "NH3": "NH3/14N-1H3/CoYuTe",
    "MM": "CH4/12C-1H4/MM",
}


def requests_for(name):
    if name == "star":
        family = "PHOENIX-ACES-AGSS-COND-2011"
        yield PHX + f"WAVE_{family}.fits"
        for temp in (4400, 4500, 4000):
            yield PHX + f"{family}/Z-0.0/lte0{temp}-4.50-0.0.{family}-HiRes.fits"
        return
    if name == "local":
        old = HOME / "exojax_save2609"
        for pair in ["H2-H2", "H2-He"]:
            yield (old / "src/exojax/spec/.database" / (pair+"_2011.cia")).as_uri()
        for filename in ("CH4-06_HITEMP2020.hdf5", "H2O.hdf5"):
            yield (old / "documents/tutorials/jupiters" / filename).as_uri()
        return
    species, isotope, line = MOL[name].split("/")
    prefix = EXO + MOL[name] + "/" + isotope + "__" + line
    for ext in ("pf", "def", "states.bz2"):
        yield prefix + "." + ext
    if name not in ("C18O", "13CO"):
        for gas in ("H2", "He"):
            yield EXO + species + "/" + isotope + "/" + isotope + "__" + gas + ".broad"
    if species == "CO":
        yield prefix + ".trans.bz2"
        return
    size = 1000 if species in ("CO2", "H2S") else 100
    start, stop = (2900, 3200) if name == "MM" else (1800, 3800)
    for lo in range(start // size * size, stop, size):
        yield prefix + f"__{lo:05d}-{lo+size:05d}.trans.bz2"


def get(uri):
    if uri.startswith("file://"):
        path = Path(uri[7:])
    else:
        path = ROOT / uri.split("/")[-1]
        local = HOME / ".database" / uri.removeprefix(EXO)
        if uri.startswith(EXO) and local.is_file():
            path = local
    if not path.is_file():
        for attempt in range(3):
            try:
                with requests.get(uri, timeout=(25, 150), stream=True) as response:
                    if response.status_code == 404:
                        return {"url": uri, "error": 404}
                    response.raise_for_status()
                    temp = path.with_suffix(path.suffix + ".part")
                    with temp.open("wb") as f:
                        for block in response.iter_content(1 << 20):
                            f.write(block)
                    if response.headers.get("Content-Length") and not response.headers.get("Content-Encoding"):
                        assert temp.stat().st_size == int(response.headers["Content-Length"])
                    with temp.open("rb") as f:
                        magic = f.read(16)
                        assert not magic.lstrip().startswith(b"<"), magic
                        if path.suffix == ".bz2":
                            assert magic.startswith(b"BZh")
                        if path.suffix == ".fits":
                            assert magic.startswith(b"SIMPLE")
                    temp.replace(path)
                break
            except (requests.RequestException, AssertionError) as exc:
                if attempt == 2:
                    print(uri, exc, flush=True)
                    return {"url": uri, "error": str(exc)}
                time.sleep(3 * (attempt+1))
    print(path.name, path.stat().st_size, flush=True)
    return dict(url=uri, path=str(path), bytes=path.stat().st_size, sha256=digest(path))


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[2:]
    with ThreadPoolExecutor(4) as pool:
        files = {name: list(pool.map(get, requests_for(name))) for name in names}
    Path(sys.argv[1]).write_text(json.dumps(files, indent=2)+"\n")
    print("Unavailable files", [f["url"] for fileset in files.values() for f in fileset if "error" in f])
