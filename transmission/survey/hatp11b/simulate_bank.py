"""Re-evaluate synthetic integration support without any frequency subsampling."""
import sys
import numpy as np
from replay import evaluate, select
from trial import WORK, OUT, read, save, digest


def main(job):
    p, base, _ = select(job, "all", 2000000)
    np.savez(OUT / "prior.npz", p=p, base=base)
    pins = {"prior.npz":digest(OUT / "prior.npz")}
    for b in "GS":
        file = OUT / (b+".npy")
        evaluate(b, p, file)
        pins[file.name] = digest(file)
    info = read(WORK / job / "samples.json")["all"]
    save(OUT / "support.json", dict(job=job, count=len(p), seed=info["seed"],
                                    calls=info["calls"], files=pins))


if __name__ == "__main__":
    main(sys.argv[1])
