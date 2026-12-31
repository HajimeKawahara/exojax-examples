"""Reconcile public HAT-P-11 b metadata. Never follow product or preview links."""
import csv
import json
from collections import Counter
from datetime import datetime, timedelta
from urllib.parse import urlencode
from urllib.request import urlopen


TREXO = "https://www.stsci.edu/~nnikolov/TrExoLiSTS/JWST/03_trexolists_extended.csv"
MAST = "https://mast.stsci.edu/api/v0/invoke"
# Proposal, observations, science activity, detectors, mode-specific fields.
MODES = {
    "Nirspec": (4105, [2, 1], "04102", ["NRS1", "NRS2"], ",grating,fxd_slit"),
    "Niriss": (5924, [1], "04102", ["NIS"], ",pupil"),
    "Miri": (2950, [3], "04103", ["MIRIMAGE"], ""),
}
FIELDS = ("filename,visit_id,exp_type,detector,apername,filter,subarray,readpatt,"
          "ngroups,nints,exsegnum,exsegtot,intstart,intend,expstart,expend,"
          "eng_qual,dataprob,isRestricted,isStale,cal_ver,crds_ctx,targprop")


def query(service, columns=None, **params):
    if columns:
        filters = [dict(paramName=k, values=v) for k, v in params.items()]
        params = dict(columns=columns, filters=filters)
    body = dict(service="Mast." + service, params=params, format="json", page=1, pagesize=10000)
    with urlopen(MAST + "?" + urlencode({"request": json.dumps(body)}), timeout=90) as response:
        result = json.load(response)
    if result["status"] != "COMPLETE" or len(result["data"]) != result["paging"]["rowsFiltered"]:
        raise ValueError(f"Failed or incomplete metadata query for {service}")
    return result["data"]


def utc(mjd):
    return (datetime(1858, 11, 17) + timedelta(days=mjd)).isoformat(timespec="milliseconds")


def coverage(rows):
    """Check inclusive integration intervals separately for each detector."""
    rows = sorted(rows, key=lambda r: r["exsegnum"])
    start = 1
    for i, r in enumerate(rows, 1):
        if (r["exsegnum"], r["exsegtot"], r["intstart"]) != (i, len(rows), start):
            raise ValueError(f"Gap, overlap or missing segment at {r['filename']}")
        if r["intend"] < start or r["isRestricted"] or r["isStale"]:
            raise ValueError(f"Check availability of {r['filename']}")
        start = r["intend"] + 1
    if not rows or any(r["nints"] != start - 1 for r in rows):
        raise ValueError("Missing or inconsistent integration coverage")
    return [(r["intstart"], r["intend"]) for r in rows]


def main():
    with urlopen(TREXO, timeout=90) as response:
        table = csv.DictReader(response.read().decode("utf-8-sig").splitlines())
        for row in table:
            if (row["hostname_nn"], row["letter_nn"]) == ("HAT-P-11", "b"):
                print(*(row[k] for k in ("ProposalID", "Observation", "Event", "Status",
                      "StartTime", "EndTime", "ObservingMode", "GratingGrism", "Subarray",
                      "ReadoutPattern", "Groups", "pl_orbper")))

    parents = query("Caom.Filtered", "obsid,obs_id,instrument_name,filters,dataRights,t_obs_release",
                    obs_collection=["JWST"], target_name=["HAT-P-11"], calib_level=[3])
    products = query("Caom.Products", obsid=",".join(str(p["obsid"]) for p in parents))
    for mode, (pid, observations, activity, detectors, extra) in MODES.items():
        print(f"https://www.stsci.edu/jwst-program-info/visits/?program={pid}")
        obs = observations + ([6] if pid == 2950 else [])  # Separate MIRI background.
        records = query("Jwst.Filtered." + mode, FIELDS + extra,
                        program=[f"{pid:05}"], observtn=[f"{o:03}" for o in obs])
        for r in sorted(records, key=lambda row: row["filename"]):
            suffix = "_rateints.fits" if r["filter"] == "F277W" else ("_cal.fits", "_calints.fits")
            if r["filename"].endswith(suffix) and f"_{activity}_" not in r["filename"]:
                print("Ancillary", r["filename"], r["targprop"], r["exp_type"],
                      r["filter"], r["nints"], r["eng_qual"])
        for o in observations:
            key = f"jw{pid:05}-o{o:03}"
            parent, = [p for p in parents if p["obs_id"].startswith(key + "_")]
            files = [f for f in products if f["parent_obsid"] == parent["obsid"]]
            if parent["dataRights"] != "PUBLIC" or not files:
                raise ValueError(f"Check access for {key}")
            print(parent["obs_id"], parent["obsid"], parent["dataRights"], utc(parent["t_obs_release"]))
            print("Level 3", sorted(f["productSubGroupDescription"] for f in files
                                    if f["calib_level"] == 3 and f["productType"] != "PREVIEW"))
            prefix = f"jw{pid:05}{o:03}"
            science = [r for r in records if r["filename"].startswith(prefix)
                       and f"_{activity}_" in r["filename"] and r["filename"].endswith("_calints.fits")]
            if ({r["visit_id"] for r in science} != {prefix[2:] + "001"}
                    or {r["targprop"] for r in science} != {"HAT-P-11"}
                    or {r["detector"] for r in science} != set(detectors)):
                raise ValueError(f"Recheck visit identity and detectors for {key}")
            for detector in detectors:
                group = [r for r in science if r["detector"] == detector]
                intervals = coverage(group)
                print(detector, intervals, sorted({(r["visit_id"], utc(r["expstart"]), utc(r["expend"]),
                      r["exp_type"], r["filter"], r.get("grating") or r.get("pupil"), r["apername"],
                      r["subarray"], r["readpatt"], r["ngroups"], r["eng_qual"], r["dataprob"],
                      r["cal_ver"], r["crds_ctx"]) for r in group}))
            stems = {r["filename"].removesuffix("_calints.fits") for r in science}
            for kind in ("uncal", "rateints", "calints", "x1dints"):
                names = {f"{stem}_{kind}.fits" for stem in stems}
                items = [f for f in files if f["productFilename"] in names and f["dataRights"] == "PUBLIC"]
                if Counter(f["productFilename"] for f in items) != Counter(names):
                    raise ValueError(f"Missing or duplicate public {kind} files for {key}")
                print(kind, len(items), sum(f["size"] for f in items), "bytes")


if __name__ == "__main__":
    main()
