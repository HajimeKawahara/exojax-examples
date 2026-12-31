"""Verify every parent payload and stage incident-frequency quadrature for proposals."""
import sys
import numpy as np
from opacity_store import check_array
from response import grid_info
from trial import OUT, WORK, read, save, digest


def quadrature(start, weights, step):
    if step == 1:
        return start, weights
    idx = (-start % step)[:, None]+np.arange(0, weights.shape[2], step)
    block = np.take_along_axis(np.pad(weights, ((0,0), (0,0), (0, step))), idx[None], axis=2)
    block /= block[0].sum(axis=1, dtype=float)[:, None]
    block[1:] -= block[0]*block[1:].sum(axis=2, keepdims=True, dtype=float)
    return (start+step-1)//step, block


def prepare(optics, step):
    root = WORK / optics
    info = read(root / "response.json")
    b = info["band"]
    grid = grid_info(info["lines"])
    if digest(root / "optics.npz") != info["sha256"]:
        raise ValueError("Changed optics")
    with np.load(root / "optics.npz") as opt:
        start, weights = quadrature(opt["start"], opt["weights"], step)
        nu = opt["nu"][::step]
        path = OUT / f"{b}.npz"
        np.savez(path, start=start, weights=weights, ratios=opt["ratios"], nu=nu,
                 ray=opt["ray"][::step], cia=opt["cia"][:, ::step])
    pins = {path.name: digest(path)}
    folder = WORK / info["lines"] / "lines"
    gases = read(folder / "opacity.json")["recipe"]["gases"]
    for gas in gases:
        path = OUT / f"{b}-{gas}.npy"
        dest = np.lib.format.open_memmap(path, mode="w+", dtype="<f4",
                                         shape=(len(grid["temps"]), grid["layers"], len(nu)))
        for i, t in enumerate(grid["temps"]):
            src = folder / f"{gas}-{t}.npy"
            check_array(src, grid)
            if digest(src) != grid["files"][src.name]:
                raise ValueError("Line array checksum mismatch")
            dest[i] = np.load(src, mmap_mode="r")[:, ::step]
        dest.flush()
        del dest
        pins[path.name] = digest(path)
        print(b, gas)
    return dict(info, step=step, files=pins)


if __name__ == "__main__":
    result = {}
    for arg in sys.argv[1:]:
        optics, step = arg.split("/")
        result[optics[3]] = prepare(optics, int(step))
    save(OUT / "pack.json", result)
