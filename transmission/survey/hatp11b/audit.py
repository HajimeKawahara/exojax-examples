"""Read-only verification of the local trials, archive and release registration."""
import argparse
from pathlib import Path
import shlex
import sys

from mceg.trial import verify
from trial import STORE, WORK, digest, read


def receipts():
    # Only named private trial logs are inspected. Never invoke a recorded command.
    group = []
    for key in WORK.glob("*/ticket"):
        name = key.parent.name
        ident = key.read_text().split(".")[0]
        root = STORE/"trials"/ident
        start = read(root/"start.json")
        if start["study"] == "jwst.transmission.hatp11b":
            group.append((start["started_at"], name, ident, start))
    return sorted(group)


def trials(commands):
    errors = {}
    for utc, name, ident, start in receipts():
        if commands:
            print(name, shlex.join(shlex.split(start["command"])[2:]))
            continue
        result = verify(ident, store=STORE, work=Path.cwd())
        finished = result["finish"]
        status = finished["execution"] if finished else "open"
        print(name, ident, status, result["status"], flush=True)
        if status != "completed" or result["status"] != "PASS":
            errors[name] = (status,result["status"])
    return errors


def archives():
    # Numeric suffixes of line grids indicate numerical resolution only.
    from response import grid_info
    for b in "GSM":
        for n in range(1,5):
            name = "lines"+b+str(n)
            root = WORK / name / "lines"
            g = grid_info(name)
            for file, pin in g["files"].items():
                if (root/file).is_symlink() or digest(root/file) != pin:
                    raise ValueError(f"Changed opacity {name}/{file}")
            print(name, len(g["files"]), "verified", flush=True)
    for name in ("inputG1a","inputSa","inputMa"):
        for file, pin in read(WORK/name/"files.json").items():
            if digest(WORK/name/file) != pin:
                raise ValueError(f"Changed training exposure {file}")
        print(name, "verified", flush=True)


def rates(freeze):
    """Reconstruct scores from each integration and invert binomial tails independently."""
    import numpy as np
    from scipy.stats import binom

    ledger = read(WORK/"pairs1/pairs.json")["ledger"]
    for key, prefix in (("calibration","power"),("confirmation","quad")):
        folder = WORK / freeze[key]
        total = read(folder/"power.json")
        masses = []
        for i, seed in enumerate(total["seeds"], 1):
            bank = WORK / (prefix+str(i))
            meta = read(bank/"result.json")
            if meta["seed"] != seed or meta["ledger"] != ledger or digest(bank/"statistics.npy") != meta["sha256"]:
                raise ValueError("Invalid synthetic input")
            masses.append(np.load(bank/"statistics.npy")[..., :3].copy())
        merged = np.logaddexp.reduce(masses)
        score = merged[:,1,:,0] - merged[:,0,:,0]
        delta = (score[1::2]-score[::2]).T
        with np.load(folder/"scores.npz") as data:
            np.testing.assert_allclose(delta,data["delta"],rtol=0.,atol=1.e-9)
            np.testing.assert_allclose(np.exp(2*merged[...,0]-merged[...,1]),data["ess"])
            np.testing.assert_allclose(np.exp(np.max(masses,axis=0)[...,2]-merged[...,0]),data["peak"])
        limit = 0.
        for row in ledger:
            d = delta[row["start"]:row["end"],1]
            if row["phase"]=="calibration":
                limit = max(limit, np.sort(d)[int(np.ceil(.975*(len(d)-1)))])
            result = total["rows"][row["phase"]+"-"+row["case"]]
            k, n = np.sum(d>total["threshold"]), len(d)
            if k!=result["k"] or n!=result["n"]:
                raise ValueError("Incorrect hit count")
            if k:
                np.testing.assert_allclose(binom.sf(k-1,n,result["lower95"]),.05)
            if k<n:
                np.testing.assert_allclose(binom.cdf(k,n,result["upper95"]),.05)
        np.testing.assert_allclose(limit,total["threshold"],rtol=0.,atol=1.e-9)
        print(prefix,len(delta),"verified synthetic scores, counts and bounds")


def registration():
    import gate
    record = read(gate.REGISTER)
    _, freeze = gate.validate(record)
    if freeze["action"] != record["action"]:
        raise ValueError("Different registered actions")
    rates(freeze)
    print("Registration", record["visit"], record["action"], "first access",gate.LEDGER.exists())
    if record["action"] == "defer":
        if gate.LEDGER.exists():
            raise RuntimeError("Unexpected access")
        try:
            gate.preflight()
        except PermissionError as e:
            if str(e) != "Access not selected by prediction/release":
                raise
            print("Expected refusal", e)
        else:
            raise RuntimeError("Hold did not block preflight")
    return record, freeze


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--commands", action="store_true")
    parser.add_argument("--arrays", action="store_true")
    parser.add_argument("--registration", action="store_true")
    parser.add_argument("--trials", action="store_true")
    args = parser.parse_args()
    if args.commands:
        trials(True)
    if args.arrays:
        archives()
    if args.registration:
        registration()
    if args.trials:
        failed = trials(False)
        print("Preserved exceptions", failed)
        if failed != {"gateTest1":("failed","FAIL"),"gateTest2":("failed","FAIL"),
                      "omit2":("interrupted","FAIL"),"refPrior1":("interrupted","FAIL")}:
            sys.exit("Check exceptions against the documented trial log.")
