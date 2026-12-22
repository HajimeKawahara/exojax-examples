# ExoJAX examples

Explore [ExoJAX](https://github.com/HajimeKawahara/exojax) through three
worked examples. Each directory describes the observations, models and checks.

| Example | Target | What you can investigate |
| --- | --- | --- |
| [Transmission spectroscopy](transmission/wasp39b/) | WASP-39b | Fit [JWST transit spectra](transmission/wasp39b/#inspect-the-observations) from NIRISS, NIRSpec and MIRI, and compare correlated-k opacity tables. |
| [Radiative–convective equilibrium (RCE)](rce/wasp18b/) | WASP-18b | Use a [JWST eclipse spectrum](rce/wasp18b/mceg/studies/wasp18b/profile/) to constrain metallicity, C/O and irradiation, and compare atmospheric equilibria. |
| [Spectral line identification](identify_lines/) | Luhman 16AB | Test whether updated water line positions, other absorbers or instrumental effects explain [40 discrepancies](identify_lines/#results) in the near-infrared spectra of two brown dwarfs. |

## Getting started

A regular checkout includes the WASP-39b spectra, the WASP-18b
[model decisions](rce/wasp18b/mceg/) and the Luhman 16AB reports.
The WASP-39b example installs ExoJAX with pip. For the WASP-18b
[CPU replay](rce/wasp18b/#replay-two-transitions), also fetch the pinned
ExoJAX submodule.

```sh
git clone --recurse-submodules https://github.com/HajimeKawahara/exojax-examples.git
cd exojax-examples/rce/wasp18b
```

For an existing clone, run `git submodule update --init --recursive` at the
repository root.

The [MIT license](LICENSE) covers the code. Published measurements retain
their source attribution and terms in the corresponding records.
