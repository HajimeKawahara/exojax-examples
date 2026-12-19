# JWST transmission spectra of WASP-39b

The seven files here were copied unchanged from the
[ExoJAX example data](https://github.com/HajimeKawahara/exojax/tree/1d7fcd13bbeff4d3f12734a5f78f4cf8f3f50acd/examples/wasp39_data).
The original collection attributes the spectra to their respective authors
under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## NIRISS SOSS

Carter, A. L. and May, E. M. (2024).
[Products and Models for “A benchmark JWST near-infrared spectrum for the exoplanet WASP-39 b”](https://zenodo.org/records/10161743).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

| Local file | Original file |
| --- | --- |
| `niriss_order1.txt` | `Fit_LimbDarkening/NIRISS_SOSS_Order1/bins_scale2.csv` |
| `niriss_order2.txt` | `Fit_LimbDarkening/NIRISS_SOSS_Order2/bins_scale2.csv` |

## NIRSpec G395H

Shotaro Tada processed these data for ExoJAX. The spectrum consists of
`wavelength.npy` (nm), `wasp39b_nirspec_g395h_rp_mean.npy` (radius ratio)
and `wasp39b_nirspec_g395h_rp_std.npy` (uncertainty).
`jwst_nirspec_g395h_disp.fits` provides the instrumental resolution curve.

## MIRI LRS

Powell, D., Feinstein, A., Lee, E., Zhang, M., Tsai, S.-M., Taylor, J.,
Kirk, J., Bell, T., Barstow, J. and Gao, P. (2023).
[Products and Models for “Sulphur Dioxide in the Mid-Infrared Transmission Spectrum of WASP-39b”](https://zenodo.org/records/10055845).
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

`miri.h5` was originally named `Eureka-wasp-39b-spectrum.h5`. It contains
`wavelength`, `dppm` and `dppm_error`.
