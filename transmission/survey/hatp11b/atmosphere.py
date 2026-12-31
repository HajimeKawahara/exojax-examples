"""Isothermal ExoJAX transmission with an opaque, continuously placed grey deck."""
import jax
import jax.numpy as jnp
import numpy as np
from astropy.constants import GM_jup, R_sun
from exojax.rt import ArtTransPure
from exojax.rt.rtransfer import rtrun_trans_pureabs_simpson
from exojax.utils.constants import kB, opacity_factor

from pack import quadrature
from response import SPOTS, grid_info
from system import MP, RSTAR
from trial import WORK, read, digest

GASES = ("H2O", "CO2", "CO", "CH4", "SO2", "H2S")
MODELS = ("all", *GASES[:5])
NAMES = ("radius", "T", "cloud", *GASES, "dT", "fG", "fS", "fM")
LOW = np.array([.035, 500., -8., *([-12.]*6), 200., 0., 0., 0.])
HIGH = np.array([.09, 1350., 0., *([-1.5]*6), 1500., .2, .2, .2])
START = np.array([.052, 850., -3., -3., -4., -4., -7., -7., -6., 650., .06, .05, .05])
F_INDEX = dict(G=10, S=11, M=12)


def from_unit(u, omit):
    free = np.array(NAMES) != omit
    p = np.full((*u.shape[:-1], len(NAMES)), -np.inf)
    p[..., free] = LOW[free]+(HIGH[free]-LOW[free])*u
    return p


def illuminate(planet, ratios, temp, fraction, xp=jnp):
    """Ratio of integrals and its derivatives, for an immaculate transit chord."""
    t = 4800.-temp
    i = xp.clip(xp.sum(t >= xp.asarray(SPOTS))-1, 0, len(SPOTS)-2)
    nodes = xp.asarray(SPOTS)
    u = (t-nodes[i])/(nodes[i+1]-nodes[i])
    color = (1.-u)*ratios[:, i]+u*ratios[:, i+1]
    denom = 1.+fraction*(color[0]-1.)
    mean = planet[0]/denom
    tangent = (planet[1:]-mean*fraction*color[1:])/denom
    return xp.concatenate((mean[None], tangent), axis=0)


def deck(h, lower, log_pressure, dtype):
    """Project the full pressure cells onto chords above a clipped lower disk."""
    visible = jnp.clip((log_pressure+10.)*(len(h)/10.)-jnp.arange(len(h)), 0., 1.)
    height = h*visible
    upper = lower+h
    edge = upper-height
    impact = jnp.concatenate([edge+.5*height, edge])[:, None]
    chord = 2.*(jnp.sqrt(jnp.maximum(0., upper**2-impact**2))-
                jnp.sqrt(jnp.maximum(0., lower**2-impact**2)))/h
    radius2 = (lower[-1]+jnp.sum(h-height))**2
    return chord.astype(dtype), height.astype(dtype), edge.astype(dtype), radius2


def solver(grid, nu):
    art = ArtTransPure.from_pressure_boundaries(1.e-10, 1., grid["layers"], nu_grid=nu)
    art.change_temperature_range(500., 1350.)
    np.testing.assert_allclose(art.pressure, grid["pressure"], rtol=1.e-12)
    pressure = jnp.asarray(art.pressure)
    mass = jnp.asarray(grid["masses"])
    temperatures = grid["temps"]
    step = temperatures[1]-temperatures[0]
    if not np.all(np.diff(temperatures) == step):
        raise ValueError("Use evenly spaced temperature nodes")

    def high(p, data, reference=False, haze=0., gradient=0.):
        dtype = jnp.float64 if reference else jnp.float32
        lines, ray, cia = data[:3]
        rstar, t, cloud = p[:3]
        vmr = 10.**p[3:9]
        bulk = 1.-vmr.sum()
        mw = bulk*(.85*2.01588+.15*4.0026)+mass @ vmr
        mu = jnp.full_like(pressure, mw)
        r = rstar*(RSTAR*R_sun.cgs.value)
        gravity = (MP*GM_jup.cgs.value)/r**2
        profile = jnp.full_like(pressure, t)
        if gradient:
            profile = profile+gradient*(jnp.log10(pressure)+5.)
        h, lower = art.atmosphere_height(profile, mu, r, gravity)
        g = gravity/(lower+.5*h)**2
        idx = (t-temperatures[0])/step
        i = jnp.clip(jnp.floor(idx).astype(int), 0, len(temperatures)-2)
        f = idx-i
        if gradient:
            a = (profile-temperatures[0])/step
            i = jnp.clip(jnp.floor(a).astype(int), 0, len(temperatures)-2)
            f = (a-i)[:, None]
        interp = f.astype(dtype)

        def mix(x, v):
            if gradient:
                k = jnp.arange(len(pressure))
                return x[i,k]*((1.-interp)*v)+x[i+1,k]*(interp*v)
            return x[i]*((1.-interp)*v)+x[i+1]*(interp*v)

        xs = sum(mix(x, v.astype(dtype)) for x,v in zip(lines, vmr, strict=True))
        continuum = bulk*ray
        if haze:
            continuum += haze*(jnp.asarray(nu)/1.e4)**4
        collision = (1.-f)*cia[i]+f*cia[i+1]
        if reference:
            tau = art.opacity_profile_xs(xs+continuum, 1., mu, g)
            logcia = jnp.log10(collision)
            if not gradient:
                logcia = logcia[None, :]
            tau += art.opacity_profile_cia(logcia, profile, bulk, bulk, mu, g)
        else:
            ci = collision*(1.e6*bulk**2/kB)
            ci = ci/t if not gradient else ci/profile[:, None]
            col = opacity_factor*jnp.asarray(art.dParr)/(mu*g)
            tau = (xs+continuum.astype(dtype)+pressure.astype(dtype)[:, None]*ci.astype(dtype))
            tau *= col.astype(dtype)[:, None]
        chord, dz, edge, disk = deck(h, lower, cloud, dtype)
        mid, bottom = jnp.split(chord @ tau, 2)
        area = rtrun_trans_pureabs_simpson(mid, bottom, edge, dz)
        result = 1.e6*rstar**2*(area-edge[-1]**2+disk)
        if reference:
            full = 1.e6*rstar**2*art.run(tau, profile, mu, r, gravity)
            return result, full
        return result

    def sample(depth, data):
        start, w = data[3:5]
        index = start[:, None]+jnp.arange(w.shape[2], dtype=start.dtype)
        flux = depth.astype(jnp.float32)[index]
        # Center the depth first to limit float32 cancellation in response tangents.
        return jnp.sum((flux-3400.)*w, axis=-1).astype(jnp.float64).at[0].add(3400.)

    def predicted(p, data):
        return sample(high(p, data), data)
    return high, sample, predicted


def load_band(b, job="pack1", thin=1, t_slice=slice(None), verify=True):
    root = WORK / job
    packed = (root / "pack.json").exists()
    info = read(root / "pack.json")[b] if packed else read(root / "response.json")
    if info["band"] != b:
        raise ValueError("Wrong band")
    grid = grid_info(info["lines"])
    folder = WORK / info["lines"] / "lines"
    if read(folder / "opacity.json")["recipe"]["gases"] != list(GASES):
        raise ValueError("Check line ordering")
    src = root / (f"{b}.npz" if packed else "optics.npz")
    if verify and digest(src) != (info["files"][src.name] if packed else info["sha256"]):
        raise ValueError("Bad response")
    with np.load(src) as f:
        nu = f["nu"][::thin]
        start, weights = quadrature(f["start"], f["weights"], thin)
        ray, cia, ratios = f["ray"][::thin], f["cia"][t_slice, ::thin], f["ratios"]
        if start.max()+weights.shape[2] > len(nu):
            raise ValueError("Insufficient support")
    grid["temps"] = grid["temps"][t_slice]

    def stack(gas):
        if packed:
            path = root / f"{b}-{gas}.npy"
            if verify and digest(path) != info["files"][path.name]:
                raise ValueError("Bad line archive")
            array = np.load(path, mmap_mode="r")[t_slice, :, ::thin]
        else:
            array = np.empty((len(grid["temps"]), grid["layers"], len(nu)), dtype="<f4")
            for i, t in enumerate(grid["temps"]):
                path = folder / f"{gas}-{t}.npy"
                if verify and digest(path) != grid["files"][path.name]:
                    raise ValueError("Bad line array")
                array[i] = np.load(path, mmap_mode="r")[:, ::thin]
        return jnp.asarray(np.ascontiguousarray(array))

    data = (tuple(stack(g) for g in GASES), *map(jnp.asarray, (ray, cia, start.astype("i4"),
                                                             weights, ratios)))
    return solver(grid, nu), data
