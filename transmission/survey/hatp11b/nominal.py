"""Rebuild the reserved visit response from the frozen nominal design only."""
import numpy as np
from scipy.special import ndtr

from response import finite, instrument, stellar
from system import RV
from exojax.utils.constants import c
from trial import WORK, OUT, read, save, digest


def main():
    source = WORK / "design1"
    nominal = source / "nominal.npz"
    config = read(source/"G2.json")
    assert config["reserved"] and config["nominal_sha256"] == digest(nominal)
    with np.load(nominal) as f:
        d = dict(f)
    opt = WORK / "optG1"
    assert read(opt/"response.json")["sha256"] == digest(opt/"optics.npz")
    with np.load(opt/"optics.npz") as f:
        nu = f["nu"]
        response, errors = finite(nu,d,"G")
        for k in ("start","weights","ratios","sigma"):
            np.testing.assert_array_equal(f[k],response[k])
    path = OUT/"response.npz"
    np.savez(path, **response)
    # Finite differences of separately integrated quiet and spotted photons.
    light, colors = stellar(nu)
    wave, width = d["wave"], d["width"]
    lo, hi, sig, frac = instrument(wave,width,"G")
    error = []
    approximation = []
    for i in np.linspace(0,len(wave)-1,48,dtype=int):
        ix = response["start"][i]+np.arange(response["weights"].shape[2])
        vel = c*np.log(nu[ix]*wave[i]/1.e4)-RV
        line = 3500.-300.*np.exp(-.5*((vel-20.)/10.)**2)
        def depth(shift,lsf):
            v = vel+shift*.2*(hi[i]-lo[i])
            s = sig[i]*np.sqrt(1.-frac[i]+frac[i]*np.exp(.2*lsf))
            a = (ndtr((v+hi[i])/s)-ndtr((v+lo[i])/s))*light[ix]
            return (a @ line)/(a @ (.88+.12*colors[1,ix]))
        p = response["weights"][:,i].astype(float) @ line
        r = response["ratios"][:,1,i]
        mean = p[0]/(.88+.12*r[0])
        derivative = (p[1:]-.12*mean*r[1:])/(.88+.12*r[0])
        for j,offset in enumerate(np.eye(2)):
            delta = 1.e-4*offset
            exact = (depth(*delta)-depth(*-delta))/(2.e-4)
            error.append(abs(exact-derivative[j]))
            for sign in (-1.,1.):
                approximation.append(abs(depth(*(sign*offset))-mean-sign*derivative[j]))
    assert max(error) < 1.e-3
    result = dict(role="G2", source=config["nominal_sha256"], sha256=digest(path),
                  response_equal=True, exodepot_L1=max(errors), derivative_error_ppm=max(error),
                  linearization_one_sigma_ppm=max(approximation), rows=len(wave))
    print(result)
    save(OUT / "nominal.json", result)


if __name__ == "__main__":
    main()
