"""Fetch only single-exposure training inputs in the registered selection."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
import subprocess
import sys
import time

from astropy.io import fits
import requests

from intake import VISITS, filenames
from trial import OUT, WORK, digest, save, read

MAST = "https://mast.stsci.edu/api/v0.1/Download/file"
TRAIN = ("G1", "S", "M")


def catalog(role):
    if role not in TRAIN:
        raise PermissionError("The training loader cannot open a reserved visit")
    source = WORK / "intake1" / f"{role}.json"
    expected = read("mceg/evidence/visits11.json")["visits"][role]["catalog_sha256"]
    if digest(source) != expected:
        raise ValueError("Changed catalog")
    data = read(source)
    if sorted(r["filename"] for r in data) != sorted(filenames(role)):
        raise ValueError("Unexpected exposure")
    return data


def fetch(row):
    name = row["filename"]
    if name not in {f for role in TRAIN for f in filenames(role)}:
        raise PermissionError("Exposure outside the training list")
    path = OUT / name
    for i in range(4):
        try:
            with requests.get(MAST, params={"uri": "mast:JWST/product/" + name},
                              stream=True, timeout=(30, 180), allow_redirects=False) as resp:
                if resp.status_code != 200:
                    raise OSError(f"MAST HTTP {resp.status_code}")
                with path.open("wb") as file:
                    for block in resp.iter_content(2**20):
                        file.write(block)
            if path.stat().st_size != row["fileSize"] or digest(path, "md5") != row["checksum"]:
                raise OSError("File size or published checksum mismatch")
            break
        except (OSError, requests.RequestException) as exc:
            print(name, i, str(exc)[:220])
            if i == 3:
                raise
            time.sleep(3 * (i + 1))
    with fits.open(path) as hdus:
        hdr = hdus[0].header
        if (hdr["VISIT_ID"] != row["visit_id"] or hdr["DETECTOR"] != row["detector"]
                or hdr["INTSTART"] != row["intstart"] or hdr["INTEND"] != row["intend"]
                or hdr["CAL_VER"] != row["cal_ver"] or hdr["CRDS_CTX"] != row["crds_ctx"]):
            raise ValueError(f"FITS header disagrees with catalog for {name}")
    path.chmod(0o400)
    print("Verified", name)
    return name, digest(path)


def main(role):
    data = catalog(role)
    subprocess.run([sys.executable, "-IB", "-m", "mceg", "state", "mceg/studies/survey.yaml",
                    "--require-decision", "sample/cohort"], check=True, stdout=subprocess.DEVNULL)
    with (OUT / "event").open("x") as f:
        print(role, VISITS[role][0], datetime.now(timezone.utc).isoformat(), file=f, flush=True)
        os.fsync(f.fileno())
    with ThreadPoolExecutor(2) as pool:
        pins = dict(pool.map(fetch, data))
    save(OUT / "files.json", pins)


if __name__ == "__main__":
    main(sys.argv[1])
