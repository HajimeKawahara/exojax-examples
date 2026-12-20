# ExoJAX examples

This repository contains worked examples that use [ExoJAX](https://github.com/HajimeKawahara/exojax).
Each example documents its inputs, dependencies and checks in its own directory.

## Transmission spectroscopy

[WASP-39b](transmission/wasp39b/) covers JWST NIRSpec retrievals, a joint
NIRISS, NIRSpec and MIRI fit, and a comparison of correlated-k tables.
Start with the [bundled spectra](transmission/wasp39b/#inspect-the-observations)
in a regular checkout. This example installs ExoJAX with pip.

## Radiative–convective equilibrium

[WASP-18b](rce/wasp18b/) uses a [JWST eclipse spectrum](rce/wasp18b/mceg/studies/wasp18b/profile/)
to constrain the metal abundance, C/O ratio and irradiation. Explore
the atmospheric equilibria, run the short
[CPU replay](rce/wasp18b/#replay-two-transitions) or inspect the
[model decisions](rce/wasp18b/mceg/) without installing JAX.

```sh
git clone --recurse-submodules https://github.com/HajimeKawahara/exojax-examples.git
cd exojax-examples/rce/wasp18b
```

For an existing clone, run `git submodule update --init --recursive` at the
repository root. The example pins the numerical provider used for its tests.
The [MIT license](LICENSE) covers the code. Published measurements retain
their source attribution and terms in the corresponding records.
