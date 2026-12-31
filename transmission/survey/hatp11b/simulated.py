"""Generate independent calibration, verification and diagnostic visit pairs."""
import numpy as np
from injections import NULLS, STRENGTHS, EXTRA, Pairs
from trial import OUT, WORK, save, read, digest


def main():
    config = read(WORK / "design1/design.json")
    if digest("hatp11b/design.md") != config["design"]:
        raise ValueError("Design changed")
    pairs = Pairs()
    settings = config["settings"]
    ledger = []
    offset = 0
    for phase, cases in (("calibration", NULLS), ("verification", (*NULLS, *STRENGTHS)),
                         ("diagnostics", EXTRA)):
        count = settings["diagnostic_count" if phase == "diagnostics" else "count"]
        for case in cases:
            g, s, v = pairs.sample(settings[phase], case, count)
            path = OUT / f"{phase}-{case}.npz"
            np.savez(path, g=g, s=s, v=v)
            ledger.append(dict(phase=phase, case=case, start=offset, end=offset+count,
                               file=path.name, sha256=digest(path)))
            offset += count
            print(phase, case, offset)
    save(OUT / "pairs.json", dict(ledger=ledger, count=offset, settings=settings))


if __name__ == "__main__":
    main()
