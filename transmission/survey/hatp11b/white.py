"""Propagate the timing and shape fits independently of any spectral inference."""
import sys
import numpy as np
from photometry import estimate_white
from trial import OUT, WORK, read, save, digest


def main(job):
    summary = {}
    for detector, record in read(WORK / job / "qc.json").items():
        src = WORK / job / (detector+".npz")
        if digest(src) != record["sha256"]:
            raise ValueError("Changed light curves")
        with np.load(src) as data:
            light, info = estimate_white(data, detector)
        dest = OUT / (detector+".npz")
        np.savez(dest, **light)
        print(detector, info)
        summary[detector] = dict(info, sha256=digest(dest))
    save(OUT / "fits.json", summary)


if __name__ == "__main__":
    main(sys.argv[1])
