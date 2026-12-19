# ExoJAX examples

This repository contains worked examples that use [ExoJAX](https://github.com/HajimeKawahara/exojax).
Each example documents its inputs, dependencies and checks in its own directory.

## Radiative–convective equilibrium

[WASP-18b](rce/wasp18b/) follows atmospheric equilibria, checks their
derivatives and replays measured NUTS trajectories. Start with the short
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
