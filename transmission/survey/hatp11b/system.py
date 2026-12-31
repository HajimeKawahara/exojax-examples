"""Pre-JWST HAT-P-11 parameters. BJD(TDB) minus 2400000.5 and SI units."""
import numpy as np
from astropy.constants import GM_sun, GM_jup, R_sun

# Chachan et al. 2019 ephemeris. Yee et al. 2018 masses and stellar temperature.
PERIOD = 4.88780228
EPOCH = 2456218.866182 - 2400000.5
MSTAR, MP, TEFF = .809, .07362426, 4780.
# Huber et al. 2017 Table 2. Convert the argument to the planet convention.
ECC, OMEGA, INC, AR = .26459, 17.774, 89.05, 14.68
A = ((MSTAR*GM_sun.value + MP*GM_jup.value)*(PERIOD*86400/(2*np.pi))**2)**(1./3.)
RSTAR = A / AR / R_sun.value
IMPACT = AR*np.cos(np.deg2rad(INC))*(1.-ECC**2)/(1.+ECC*np.sin(np.deg2rad(OMEGA)))
KP = 2*np.pi*A*np.sin(np.deg2rad(INC))/(PERIOD*86400*1.e3*np.sqrt(1.-ECC**2))
SYSTEMIC = -63.452
RV = SYSTEMIC-KP*ECC*np.cos(np.deg2rad(OMEGA))


def center(time):
    return EPOCH+PERIOD*round((np.mean(time)-EPOCH)/PERIOD)


def limb(w):
    """Approximate the quiet quadratic law from a grey LTE atmosphere."""
    mu = np.linspace(.05, 1., 60)[:, None]
    t = TEFF*(.75*(mu+2./3.))**.25
    planck = 1./np.expm1(14387.77/(t*np.atleast_1d(w)))
    x = np.column_stack((1.-mu, (1.-mu)**2))
    return np.linalg.lstsq(x, 1.-planck/planck[-1], rcond=None)[0]
