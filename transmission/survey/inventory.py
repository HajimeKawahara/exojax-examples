"""List JWST transit candidates from public metadata, without opening any spectra."""
import csv
from collections import defaultdict
import json
import sys
from urllib.parse import urlencode
from urllib.request import urlopen


TREXO = "https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/03_trexolists_extended.csv"
MAST = "https://mast.stsci.edu/api/v0/invoke"
MODES = {"NIRSPEC/SLIT": "G395H", "NIRISS/SOSS": "SOSS", "MIRI/SLITLESS": "LRS"}


def candidates(visits, catalog):
    if catalog["status"] != "COMPLETE" or len(catalog["data"]) != catalog["paging"]["rowsFiltered"]:
        raise ValueError("Incomplete MAST response. Check pagination before using the inventory.")
    access = defaultdict(list)
    for row in catalog["data"]:
        mode = MODES[row["instrument_name"]]
        if mode == "G395H" and ("G395H" not in row["filters"] or "s1600a1" not in row["obs_id"]):
            continue
        access[row["obs_id"].split("_")[0], mode].append(row["dataRights"])

    targets = defaultdict(set)
    for row in visits:
        if row["Event"] != "Transit" or row["Status"] != "Archived":
            continue
        mode = row["ObservingMode"]
        if mode == "BOTS":
            mode = row["GratingGrism"]
        if mode in MODES.values():
            key = f"jw{int(row['ProposalID']):05d}-o{int(row['Observation']):03d}"
            targets[row["hostname_nn"], row["letter_nn"]].add((mode, key))

    for (host, planet), observations in sorted(targets.items()):
        if not any(mode == "G395H" for mode, _ in observations):
            continue
        ids = defaultdict(list)
        for mode, key in sorted(observations):
            rights = access[key, mode]
            if rights == ["PUBLIC"]:
                ids[mode].append(key)
            else:
                reason = rights[0] if len(rights) == 1 else "CHECK_MATCH"
                ids["excluded"].append(f"{mode}/{key}/{reason}")
        yield [host, planet, *(" ".join(ids[m]) for m in (*MODES.values(), "excluded"))]


if __name__ == "__main__":
    query = {
        "service": "Mast.Caom.Filtered", "format": "json", "pagesize": 10000, "page": 1,
        "params": {
            "columns": "obs_id,instrument_name,filters,dataRights",
            "filters": [
                {"paramName": "obs_collection", "values": ["JWST"]},
                {"paramName": "instrument_name", "values": list(MODES)},
                {"paramName": "calib_level", "values": [3]},
            ],
        },
    }
    with urlopen(TREXO, timeout=60) as response:
        rows = csv.DictReader(response.read().decode("utf-8-sig").splitlines())
    with urlopen(MAST + "?" + urlencode({"request": json.dumps(query)}), timeout=60) as response:
        mast = json.load(response)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["host", "planet", "G395H", "SOSS", "LRS", "excluded"])
    writer.writerows(candidates(rows, mast))
