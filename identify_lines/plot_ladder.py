"""Compare rotational neighbors with the spectral response of each blend."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

from plot_pairs import BLUE, INK, ORANGE, limits, panel

ROOT = Path("mceg/evidence")
CASES = [
    (203837, 1.56890, "pinRev", "F2025", "Revised laboratory value"),
    (221775, 1.742305, "pinLink", "link642", "Proposed 642.64077 cm⁻¹ link"),
    (289313, 1.78675, "pinSpin", "endpoints", "Virtual splitting in W2024"),
    (282816, 1.775353, "pinSpin", "endpoints", "Virtual splitting outside Table 4"),
]


def rotation(ax, i, change, z, row):
    ids = np.array(row.neighbors.split(), int)
    j, j0 = z["labels"][ids, 3], z["labels"][i, 3]
    energy = z["pok"][ids]-z["calc"][ids]
    x = j*(j+1)-j0*(j0+1)
    a, b = np.where(x[:, None] > x)
    slope = np.median((energy[a]-energy[b])/(x[a]-x[b]))
    assert abs(np.median(energy-slope*x)-row.prediction) < 1.e-7
    ax.axvline(j0, color="#b5c1c9", lw=.8, ls=":")
    ax.plot(j, energy, "o", color=INK, ms=4)
    ax.plot(j, slope*x+row.prediction, "--", color="#6c899a", lw=1.3)
    ax.plot(j0, row.residual, "s", ms=7, mfc="white", mec=BLUE, mew=1.5)
    ax.plot(j0, row.residual+change, "D", color=ORANGE, ms=6)
    ax.set_xticks(np.arange(min(j), max(j)+1, 2))
    ax.set_ylabel("E − Ecalc  (cm⁻¹)", color=INK, fontsize=9)
    ax.margins(y=.17, x=.09)
    ax.tick_params(labelsize=8, length=2, colors=INK)
    for edge in ax.spines.values():
        edge.set_color("#c7d1d8")


def plot():
    z = np.load("data/levels.npz")
    d = pd.read_csv(ROOT/"ladder.csv", index_col="level")
    fig = plt.figure(figsize=(11.7, 10.6))
    def text(x, y, label, size=10, **kwargs):
        fig.text(x, y, label, color=INK, fontsize=size, **kwargs)
    text(.047, .95, "Water term energies and their spectral signatures", 19, weight="bold")
    text(.048, .922, "Each dashed curve excludes the target J. The spectral changes include all named members of the blend.", 10.5)
    keys = [("o", INK, "Neighbors"), ("s", BLUE, "Original term"), ("D", ORANGE, "Proposed term"),
            ("-", BLUE, "Observed − model"), ("-", ORANGE, "Predicted change")]
    handles = [Line2D([], [], linestyle=mark if mark == "-" else "none",
                      marker="none" if mark == "-" else mark,
                      color=c, markerfacecolor="white" if mark == "s" else c,
                      lw=2 if c == ORANGE else 1, ms=5) for mark, c, _ in keys]
    fig.legend(handles, [label for _, _, label in keys], ncol=5, loc="center left",
               bbox_to_anchor=(.038, .89), frameon=False, fontsize=9.5)
    for x, label in zip([.198, .515, .823], ["Rotational sequence", "Luhman 16A", "Luhman 16B"]):
        text(x, .848, label, 11, weight="bold", ha="center")
    for k, (i, target, trial, name, label) in enumerate(CASES):
        fixed = pd.read_csv(ROOT/f"{trial}_fixed.csv")
        sample = pd.read_csv(ROOT/f"{trial}_samples.csv")
        ab = sample[sample.target == target].copy()
        ab["delta"] = ab[name]
        row = fixed[(fixed.target == target) & (fixed["mode"] == "marginal") &
                    (fixed.prediction == name)].set_index("component")
        assert len(row) == 2 and row.delta.nunique() == 1
        change = row.delta.iloc[0]
        y = .677-.181*k
        text(.049, y+.137, f"{target:.6f} µm    ·    upper {i}    ·    ΔE = {change:+.4f} cm⁻¹", weight="bold")
        text(.555, y+.137, label)
        ax = fig.add_axes([.089, y, .222, .119])
        rotation(ax, i, change, z, d.loc[i])
        if k == len(CASES)-1:
            ax.set_xlabel("Rotational quantum number J", fontsize=9, color=INK)
        for j, c in enumerate("AB"):
            ax = fig.add_axes([.381+.308*j, y, .267, .119])
            panel(ax, ab[ab.component == c], limits(ab), k == len(CASES)-1)
    text(.049, .066, "The left panels subtract the calculated POKAZATEL energy. The spectra use fixed amplitudes and share a flux scale within each row.", 9)
    text(.049, .047, "The second proposal conflicts with the absolute W2024 energies. The last two rely on calculated spin splittings.", 9)
    text(.049, .028, "Spectra from Ishikawa et al. (2025). Term data from POKAZATEL and Furtenbacher et al. (2024, 2025).", 9)
    fig.savefig("ladder.pdf", metadata={"CreationDate": None})
    fig.savefig("ladder.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    plot()
