"""Fetch photosphere and spot templates for HAT-P-11. No observations."""
import requests
from astropy.io import fits
from trial import OUT, digest, save

ROOT = "https://phoenix.astro.physik.uni-goettingen.de/data/HiResFITS/"
GRID = "PHOENIX-ACES-AGSS-COND-2011"


def fetch():
    files = {"wave": "WAVE_" + GRID + ".fits"}
    for temperature in (3300, 3700, 4000, 4300, 4600, 4800):
        files[str(temperature)] = f"{GRID}/Z+0.5/lte0{temperature}-4.50+0.5.{GRID}-HiRes.fits"
    receipt = {}
    for name, tail in files.items():
        url = ROOT + tail
        p = OUT / (name + ".fits")
        result = requests.get(url, timeout=120)
        result.raise_for_status()
        p.write_bytes(result.content)
        receipt[name] = dict(url=url, sha256=digest(p), pixels=len(fits.getdata(p)))
        print(name, receipt[name]["pixels"])
    if len({row["pixels"] for row in receipt.values()}) != 1:
        raise ValueError("Inconsistent PHOENIX wavelength grid")
    save(OUT / "sources.json", receipt)


if __name__ == "__main__":
    fetch()
