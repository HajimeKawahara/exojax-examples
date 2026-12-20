# Fitting the WASP-18b eclipse spectrum

**The best fit moves away from the old C/O limit, but C/O = 0.20 still fits well.**
Lowering the search floor from 0.20 to 0.001 puts the minimum at 0.1351.
For 121 eclipse depths and three free parameters, χ² falls from 98.7555 to
98.5294. The largest change in any predicted depth is 0.125 times that bin's
uncertainty. The residuals of the new fit have an RMS of 84 ppm.

![Eclipse spectrum, source fractions by wavelength, temperature profiles and thermal contribution by pressure](../../../../documents/design/rce/p8_eclipse_2026-12-20.png)

## Where does the light come from?

**By absorber.** The colored areas under the best fit show the main
sources of eclipse depth. The map below separates all eight line absorbers,
the H⁻ continuum, both collision-induced absorption (CIA) pairs and
reflected starlight. Read down a column to compare their shares at one
wavelength. The color scale is logarithmic.

TiO supplies 77% of the modeled depth at 0.855 µm, H⁻ supplies 76% at
1.074 µm, and H₂O supplies 99% at 1.875 µm. CO reaches 12% at 2.357 µm.
Both CIA shares peak at 2.287 µm, with 1.13% from H₂–H₂ and 0.14% from
H₂–He. Each number refers to one wavelength bin.

At each native wavenumber we split the thermal flux escaping from each
layer in proportion to each absorber's share of its absorption optical
depth. This works because the absorbers share a thermal source in local
thermodynamic equilibrium. We kept the fitted atmosphere and total
attenuation fixed. A large share alone cannot establish a detection.

**By pressure.** Read temperature on the bottom axis and thermal
contribution on the top axis. For each wavelength bin we divided the
thermal flux from each layer by the atmospheric thermal flux in that bin
and by the layer width in log₁₀ pressure. The resulting curve integrates
to one over log₁₀ pressure. The purple curve averages the 121 bins
equally. The band spans their 10th to 90th percentiles at each pressure.
The mean peaks in the layer centered at **43 mbar**. Individual bins
peak between 26 and 253 mbar. The band shows this variation with
wavelength and carries no statistical confidence level.

## How much can each parameter change?

We fixed one parameter at a time and refitted the other two. The table
shows where χ² rose by 1 or 3.84146 from its minimum. These are nominal
single-parameter profile likelihood intervals.

| Parameter | Best fit | 68.27% | 95% |
| --- | ---: | --- | --- |
| Metal/H relative to the reference mixture | 1.7411 | 1.2353–2.2870 | 0.6389–2.9140 |
| C/O by number | 0.1351 | 0.0273–0.2804 | Lower end unresolved, upper crossing 0.4234 |
| Irradiation factor | 0.6382 | 0.6288–0.6474 | 0.6158–0.6563 |

![Profile likelihoods for the metal scale, C/O and irradiation](../../../../documents/design/rce/p8_profiles_2026-12-20.png)

The points are evaluated fits. Lines guide the eye. The orange diamond
marks the old optimum inside the shaded 68.27% interval. At the lowest
positive C/O tested (0.001), Δχ² is only 1.7474. The lower side never
reaches the 95% line. The upper crossing uses the same two-sided threshold.

## Assumptions

- We used the ExoSpecDB spatial GLS 0.1.0 r1 reduction of the JWST/NIRISS
  SOSS eclipse observed in program 1366, observation 021. This is an
  independent reduction of the observation described by
  [Coulombe et al. (2023)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10412449/).
  We kept 121 of 122 bins according to the acceptance flag, fixed timing
  and geometry, and used the supplied independent Gaussian errors.
- We followed one 122-layer radiative–convective equilibrium solution
  (P8 initialized from P7). We evaluated the emission model at resolving
  power 700 and binned it to match the data. The metal scale (0.1–10) multiplies
  metal/H number ratios at fixed H and He. Changing C/O (0.001–1.2)
  preserves scaled C + O. The irradiation factor (0.1–1) multiplies
  the geometrically diluted incident stellar flux.
- The intervals describe this solution and error model. Their coverage
  near the search boundary is uncalibrated. Other equilibria, grid and
  opacity errors, and correlated noise could change the result. We
  estimated no posterior.

## Check the numbers on a CPU

From `rce/wasp18b/` with the [replay environment](../../../../#replay-two-transitions),
run the numerical test and inspect the [MCEG record](../profile-use.yaml).

```sh
PYTHONPATH=src .venv/bin/python -m pytest -q tests/rce_study/test_profile.py
.venv/bin/python tools/review_rce_study.py --summary --require wasp18b.profile
```

- [`spectra.csv`](spectra.csv) gives the wavelength in µm and 14 planet-to-star
  flux ratios per bin. The test reads `settings.observed` and `settings.sigma`
  from [the existing observation](../continued_turn.json) in the same order
  and units. Multiply ratios by 10⁶ for ppm.
- [`points.csv`](points.csv) gives the three parameters on linear scales for each
  spectrum. The test recomputes χ² and Δχ², checks all 11 crossings within
  0.002 and identifies the C/O search floor separately.
- [`temperatures.csv`](temperatures.csv) gives both profiles in kelvin at each
  pressure in bar. The final row is the bottom boundary.
- [`emission.csv`](emission.csv) gives the best-fit planet-to-star flux
  ratio from each source. Sum the columns after wavelength to recover
  `best` in `spectra.csv`.
- [`contribution.csv`](contribution.csv) gives each layer's escaping
  thermal flux ratio between `top_bar` and `base_bar`. Columns `bin_000`
  to `bin_120` follow the row order of `spectra.csv`. Sum over layers
  and add `reflected` and `bottom` from `emission.csv` to recover the
  same spectrum.

The [emission calculation](../../../../examples/_rce_wasp18b_emission.py) uses the
[P8 cell source](../../../../results/_rce_wasp18b_p8_cell_source.py).
With opacity fixed, thermal transfer is linear in the source. Differentiating
the outgoing flux with respect to a multiplier on each cell's source
therefore isolates its escaping flux. We applied the same instrument
response and bin weights to every component. An [isothermal test](../../../../tests/integration/offline/examples/test_rce_wasp18b_emission.py)
checks the layer contributions against the loss of transmission times
the Planck source. The [shared equations](../../../README.md#inspect-the-shared-equations)
describe the flux ratio, absorber partition and pressure normalization.

The original run used symmetric finite differences in log₁₀ metal scale,
C/O and the natural log of irradiation. For each free coordinate, we
divided the derivative of χ²/2 by the norm of the corresponding spectral
derivative in bin error units. The last two columns of `points.csv` give
the largest absolute scaled derivative and the smallest eigenvalue
of the Hessian scaled on both axes.
The CPU test checks these recorded diagnostics and starts from the saved
spectra. Regenerating the atmospheres and derivatives requires the original
inputs. The [contract](../contract.yaml) records the run revisions and
the modified ExoGibbs source digest under `eclipse_profile`.
