"""Plot the measured second tree in signed integration order."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from replay_rce_p8_requests_2026_12_15 import STUDY, require, reviewed


def plot(output):
    r = reviewed(STUDY/"second_response.json")
    steps = [0]
    for edge in r["edges"]:
        require(edge["target"] == len(steps), "Unexpected edge order")
        steps.append(steps[edge["source"]]+edge["direction"])
    order = np.argsort(steps)
    x = np.array(steps)[order]
    require(np.all(np.diff(x) == 1), "Gaps in the physical path")
    p = np.array([row["parameters"] for row in r["refreshed"]])
    selected = r["selected"]
    ink, blue, rust, grey = "#203747", "#007B78", "#B7492A", "#647887"
    fig, (a, b) = plt.subplots(2, 1, figsize=(10, 6.1), sharex=True, height_ratios=[1, 1.45])
    fig.subplots_adjust(left=.095, right=.975, top=.838, bottom=.15, hspace=.23)
    fig.text(.035, .925, "Second NUTS transition on the 122-layer column", size=17, weight="bold", color=ink)
    fig.text(.035, .873, "The sampler used all 15 new physical evaluations. Both approximations were tested afterwards.",
             color=ink, size=11)
    for ax in (a, b):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE7EC", linewidth=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=grey, labelsize=10, pad=5)
        for index in (0, selected):
            ax.axvline(steps[index], color="#ABBEC6", ls=":", lw=1.1, zorder=0)
    a.plot(x, p[order, 1], "o-", lw=1.8, color=ink, ms=5)
    a.set(ylim=(.22, .433), yticks=[.25, .30, .35, .40], xlim=(x[0]-.35, x[-1]+.35))
    a.set_ylabel("C/O", color=ink, labelpad=12)
    for index, label, color in ((0, "Start", grey), (selected, "Selected", blue)):
        a.scatter(steps[index], p[index, 1], color=color, edgecolor="white", s=110, zorder=3)
        a.annotate(f"{label}  {p[index, 1]:.3f}", (steps[index], p[index, 1]), xytext=(0, 31),
                   textcoords="offset points", weight="bold", color=color, ha="center")
    b.axhspan(0, .3, color="#E6F4EF", zorder=-1)
    b.axhline(.3, ls="--", lw=1.2, color=grey)
    b.text(-5.2, .355, "Limit 0.3", size=10, color=grey)
    for key, label, color, marker in (("original", "Initial derivative", rust, "s"),
                                       ("refreshed", "Derivative at the start of this turn", blue, "o")):
        errors = np.array([t["weighted_norm"] for t in r[key]])
        b.plot(x, errors[order], marker+"-", color=color, lw=1.9, ms=5, label=label)
    b.set(xticks=x, ylim=(-.06, 1.61), yticks=[0, .5, 1., 1.5])
    b.set_ylabel("Weighted spectral error", color=ink, labelpad=12)
    b.set_xlabel("Signed leapfrog step from the start of this turn", color=ink, labelpad=10)
    b.legend(frameon=False, loc="upper center", labelcolor=ink, fontsize=10)
    fig.text(.035, .028, "The error is the norm over 121 bins after dividing each difference by the reported uncertainty.",
             size=10, color=grey)
    with output.open("xb") as out:
        fig.savefig(out, format="png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(parser.parse_args().output)
