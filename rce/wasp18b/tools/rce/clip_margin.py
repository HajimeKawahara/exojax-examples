"""Bounds for a log opacity near the numerical floor of a Hermite table."""

from fractions import Fraction as F
import math


def interval(row, temperature, radius):
    """Evaluate the stored cubic with rational arithmetic on a temperature interval.

    A pressure-weighted pair of input rows defines the coefficients. The
    returned bounds enclose every temperature in the given interval for
    these exact inputs. The slope is with respect to log temperature.
    """
    t, dt = F(float(temperature)), F(float(radius))
    a, b = map(F, row["inverse"])
    h = b-a
    w = F(row["weight"])
    if not (0 <= w <= 1 and 0 < dt < t and a < 1/(t+dt) < 1/(t-dt) < b):
        raise ValueError("Crossed a knot or invalid pressure weight")

    def mix(key):
        return [(1-w)*F(x)+w*F(y) for x, y in zip(*row[key], strict=True)]

    f0, f1 = mix("f")
    g0, g1 = mix("g")
    u = (1/t-a)/h
    r = dt/(t*(t-dt)*h)
    c = h*g0
    d = 3*(f1-f0)-h*(2*g0+g1)
    e = 2*(f0-f1)+h*(g0+g1)
    q = f0-F(row["floor"])+u*(c+u*(d+u*e))
    dq = c+u*(2*d+3*e*u)
    z = d+3*e*u
    variation = r*(abs(dq)+r*(abs(z)+r*abs(e)))
    upper = (abs(dq)+r*(2*abs(z)+3*r*abs(e)))/((t-dt)*h)

    def up(value):
        return math.nextafter(float(value), math.inf)

    return dict(floor_distance=float(q), minimum=-up(variation-q), maximum=up(q+variation),
                side="above" if q > variation else "below" if -q > variation else "unresolved",
                slope=float(-dq/(t*h)), maximum_slope=up(upper))
