"""Inspect ancillary channels, time trends, extraction history and common-mode proxies."""
from astropy.io import fits
import numpy as np
from scipy.ndimage import gaussian_filter1d

from exposure import train
from photometry import baseline
from trial import WORK, OUT, save, read, digest


def check():
    info = {}
    for r in ("G1","S","M"):
        raw, white = WORK / ("raw"+r+"1"), WORK / ("white"+r+("2" if r=="G1" else "1"))
        rows, root = train(r)
        for det in read(raw / "qc.json"):
            with np.load(white / (det+".npz")) as f:
                t, good, loss, residual = f["seconds"], f["good"], f["loss"], f["white"]-f["model"]
            with np.load(raw / (det+".npz")) as f:
                drift, px, reasons = f["drift"], f["pixel"], f["reason"]
            cols = {}
            history = []
            ancillary = []
            for row in rows:
                if row["detector"].lower() != det:
                    continue
                with fits.open(root / row["filename"]) as h:
                    text = h["ASDF"].data["ASDF_METADATA"][0].tobytes().decode("ascii", "ignore")
                    history.append(dict(barycentric="barycentric velocity" in text.lower(),
                        atoca="only order 1 will be decontaminated" in text,
                        atoca_warning="Precision cannot be guaranteed" in text,
                        background_step=h[0].header.get("S_BKDSUB"), photometry=h[0].header["S_PHOTOM"]))
                    if det == "mirimage":
                        background = h["EXTRACT1D"].data["BACKGROUND"][:,px]
                        ancillary.append(np.nanmedian(background, axis=1))
            def proxy(x):
                b = baseline(t, det, True)
                smooth = gaussian_filter1d(np.where(np.isfinite(x), x, np.nanmedian(x)),
                                           120./np.median(np.diff(t)))
                z = smooth-b @ np.linalg.lstsq(b[good],smooth[good],rcond=None)[0]
                model = np.column_stack((b,-loss/np.mean(loss[loss>0.])))
                diff = np.linalg.lstsq(model[good],smooth[good],rcond=None)[0][-1]
                return dict(sd=float(np.std(x[good])), slow_sd=float(np.std(z[good])),
                    transit_amplitude=float(diff), white_residual_r=float(
                    np.corrcoef(z[good],residual[good])[0,1]))
            cols["raw_gradient_pixels"] = proxy(drift)
            if ancillary:
                cols["background_MJy_sr"] = proxy(np.concatenate(ancillary))
            flagged = {str(bit):int(((reasons & bit)!=0).sum()) for bit in (1,2,4,8)}
            info[det] = dict(history=history, flags=flagged, checks=cols)
            print(det, flagged, cols, history[0])
    save(OUT / "diagnostics.json", info)


if __name__ == "__main__":
    check()
