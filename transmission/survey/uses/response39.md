# Fixed pixel responses in the WASP-39 b calculation

This local note addresses the setup and memory questions in
[ExoDepot's proposal for ExoJAX](https://github.com/HajimeKawahara/exodepot/blob/12c15539560fb90d8191f21ef201cafa3f61c7e2/methods/photon_weighted_response/UPSTREAM.md).
The survey uses the cached weights for G395H, SOSS and LRS, rebuilding them
for a different temperature table, wavelength solution, illumination or
line spread function. The reusable operation maps incident depths to
ratios of blocked to incident photons at fixed pixels. The transpose
maps pixel sensitivities back to the incident grid.

[check_response.py](../wasp39/check_response.py) compares the operator
with direct ExoJAX Gaussian integrations for 96 synthetic pixels, six
quadrature points each, on 32,768 incident samples. It includes a narrow
stellar line, a moving planetary line and wavelength-dependent widths.
The direct method reuses the denominator. The cached method stores 3,216
weights per row plus start indices, 2,470,656 bytes in all. All runs used
double precision. Absolute transit-depth errors stayed below 4.9 × 10⁻¹⁷
against the direct local integral and 1.4 × 10⁻¹³ against six full-grid
integrals. The reverse derivative agreed with an explicit sparse
transpose within 1.8 × 10⁻¹⁸.

| Device | Warm build (ms) | Direct (ms) | Cached (ms) | Calls to recover warm build | First build (ms) |
|---|---:|---:|---:|---:|---:|
| CPU | 15.40 | 7.99 | 0.421 | 2–3 | 343 |
| A100 PCIe 40 GB | 7.67 | 0.416 | 0.082 | 22–25 | 602 |

These are medians of three fresh processes per device, runs 2–4 in the
[measurements](../mceg/evidence/response39.csv). Each call time is the
median of 24 synchronized, compiled evaluations. Each break-even count is
the ceiling of warm setup time divided by the difference in per-call
times. Exclude compilation and the cost of preparing the direct reference.
With simultaneous GPU sampling in run 1, cached calls took 0.389 ms versus
0.282 ms directly and never recovered setup. Timing depends on contention.

XLA reported temporary buffers of 7,504,304 and 2,547,456 bytes for the
CPU direct and cached calls. The GPU figures were 9,893,936 and zero.
The whole GPU comparison peaked at 44,412,928 device bytes. Maximum
process RSS was 935,184 KiB for CPU and 1,112,396 KiB for GPU, including
imports and reference checks. These numbers apply only to the synthetic
fixture. Full line tables dominate memory in the atmospheric calculation.

For the next host, compare fixed responses against fresh full-grid
integrations at actual masks and edges. Recheck peak memory, derivatives
and accuracy before proposing a library interface. Calibration, time
averaging, stellar spectra and masks remain caller choices. The library
should not depend on ExoDepot. No upstream change was made.

```sh
source wasp39/env.sh
JAX_PLATFORMS=cpu python wasp39/check_response.py
JAX_PLATFORMS=cuda python wasp39/check_response.py
```
