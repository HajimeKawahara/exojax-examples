"""Separate isotope constraints from the compressed and conditional coordinates."""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from forecast import ROOT
from spectrum_plot import style, BLUE, RED, GREEN, INK, GRAY


def main():
    style()
    out = Path(os.environ["MCEG_RESULT"])
    tests = json.loads((ROOT / "carbonLink/profiles.json").read_text())["tests"]
    fig, axes = plt.subplots(1, 3, figsize=(12.4, 4.2), layout="constrained", sharey=True)
    r = 2.**np.arange(-3, 5)
    def profile(case, gas="linked", key="delta"):
        return np.array([tests[case][gas][str(x)][key] for x in r])

    for ax, title in zip(axes, ("Matched native columns", "Shared carbon isotope ratio", "Predictions from the means")):
        ax.set_xscale("log", base=2)
        ax.axhline(0., color=INK, lw=.8)
        ax.axvline(1., color=GRAY, lw=.9, ls="--")
        ax.set(xticks=r, xticklabels=["⅛", "¼", "½", "1", "2", "4", "8", "16"],
               xlabel="¹³C/¹²C relative to reference")
        ax.set_title(title, fontsize=11)
    axes[0].set_ylabel("Change in deviance from reference")
    for key, label, color in (("CO", "CO only", GREEN), ("CO2", "CO₂ only", RED), ("linked", "Both", BLUE)):
        axes[0].plot(r, profile("native", key), "o-", color=color, ms=4, label=label)
    for key, label, color in (("means", "528 means", GRAY), ("native", "3,007 columns", BLUE),
                              ("Fig2", "FIREFLy", RED)):
        axes[1].plot(r, profile(key), "o-", color=color, ms=4, label=label)
    low, extra = profile("means"), profile("means", key="extra")
    for line, label, color in ((low, "Means", GRAY), (extra, "Extra columns", GREEN), (low + extra, "Sum", BLUE)):
        axes[2].plot(r, line, "o-", label=label, color=color, ms=4)
    for ax in axes:
        ax.legend(loc="upper left")
    fig.suptitle("WASP-107 b   /   Can CO and CO₂ share a carbon isotope ratio?", fontsize=15, weight="bold")
    fig.savefig(out.with_name("carbon.png"))
    out.write_text(json.dumps(dict(summary="Exploratory carbon ratio profiles. The last panel holds the fits to the means fixed.")))


if __name__ == "__main__":
    main()
