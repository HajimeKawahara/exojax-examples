"""Check exposure ancestry and assign visits before reading any fluxes."""
import csv
from collections import Counter
from trial import WORK, OUT, digest, read, save

# Exact observation and activity, expected detector segments and integration count.
VISITS = {
    "G1": ("04105002001", "04102", ("nrs1", "nrs2"), 4, 5218),
    "G2": ("04105001001", "04102", ("nrs1", "nrs2"), 4, 5218),
    "S": ("05924001001", "04102", ("nis",), 5, 2326),
    "M": ("02950003001", "04103", ("mirimage",), 8, 15229),
}


def filenames(role):
    visit, activity, detectors, segments, _ = VISITS[role]
    return [f"jw{visit}_{activity}_00001-seg{i:03d}_{d}_x1dints.fits"
            for d in detectors for i in range(1, segments + 1)]


def select():
    with open("candidates.csv") as f:
        cohort = list(csv.DictReader(f))
    eligible = [x["host"] + " " + x["planet"] for x in cohort
                if len(x["G395H"].split()) >= 2 and x["SOSS"] and x["LRS"]]
    if eligible != ["HAT-P-11 b", "K2-18 b", "TOI-270 d"]:
        raise ValueError("Reconcile the repeat-visit candidate list")
    records = [r for inst in ("Nirspec", "Niriss", "Miri") for r in read(WORK / f"{inst}-fit.json")]
    asns = read(WORK / "associations.json")
    for r in records:
        entry = asns[r["asntable"]]
        if any(not path.startswith("jw" + r["visit_id"] + "_") for path, _ in entry["members"]):
            raise ValueError("Mixed observations")
        r["members"] = [path for path, kind in entry["members"] if kind == "science"]
        r["asn_sha256"] = entry["sha256"]
    records.extend(read(WORK / "g2-catalog.json"))
    if Counter(x["filename"] for x in records) != Counter(n for k in VISITS for n in filenames(k)):
        raise ValueError("Missing or duplicate exposure")
    entries = {}
    for role, (visit, _, detectors, count, n) in VISITS.items():
        rows = sorted((x for x in records if x["visit_id"] == visit), key=lambda x: x["filename"])
        for row in rows:
            if (row["members"] != [row["filename"].replace("_x1dints", "_rateints")]
                    or row["exsegtot"] != count or row["nints"] != n or row["productLevel"] != "2b"
                    or row["isStale"] or row["isRestricted"] or row["dataprob"] != "f"):
                raise ValueError(row["filename"])
        for d in detectors:
            seq = [r for r in rows if r["detector"].lower() == d]
            if ([r["intstart"] for r in seq] + [n+1] != [1] + [r["intend"]+1 for r in seq]
                    or len(seq) != count):
                raise ValueError("Invalid time coverage")
        dest = OUT / f"{role}.json"
        save(dest, rows)
        entries[role] = dict(visit=visit, detectors=detectors, integrations=n, files=len(rows),
                             catalog_sha256=digest(dest), sum_bytes=sum(r["fileSize"] for r in rows),
                             calibration=sorted({r["cal_ver"] + "/" + r["crds_ctx"] for r in rows}))
    save(OUT / "visits.json", dict(catalog="MAST JWST Filtered, Level 2b X1DINTS and ASN membership",
        date_utc="2026-12-31", candidates_sha256=digest("candidates.csv"), candidates=len(cohort),
        repeats_with_soss_lrs=eligible, visits=entries, reserved="G2",
        selection="First host in the priority list. Defer all others. No cross-host inference.",
        knowledge="On 2026-12-31 UTC the investigator reported no prior access by the team "
                  "and no use of known results in selecting the method or target. "
                  "This session has seen metadata only. No claim about model pretraining.",
        rule="Use single-visit extraction only. No joint products. G2 requires a separate release."))


if __name__ == "__main__":
    select()
