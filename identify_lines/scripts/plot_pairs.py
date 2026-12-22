"""Show paired H and K predictions in the native normalized flux units."""

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


GROUPS = [
    ("153353", "+0.1761", [(1.52085, "181111"), (2.02351, "181120")]),
    ("289313", "+0.3244", [(1.78675, "258019"), (2.05458, "307738")]),
    ("198288", "−0.2418", [(1.48459, "227892"), (2.08698, "227906")]),
]
INK, BLUE, ORANGE = "#162d40", "#236c96", "#c04e20"


def panel(ax, d, limit, bottom):
    ax.axhline(0, lw=.8, color="#a3b1b9")
    ax.axvline(0, lw=.65, ls=":", color="#8997a2")
    ax.scatter(d.v, d.residual, s=8, color=BLUE, linewidth=0, zorder=3)
    for group in np.split(np.arange(len(d)), np.where(np.diff(d.v) > 3.)[0]+1):
        a = d.iloc[group]
        ax.plot(a.v, a.residual, lw=.65, color=BLUE, alpha=.6)
        ax.plot(a.v, a.delta, lw=2, color=ORANGE, zorder=4)
    ax.set(xlim=(-51, 51), ylim=limit, xticks=[-40, -20, 0, 20, 40])
    ax.yaxis.set_major_locator(plt.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(labelsize=8, labelbottom=bottom, length=2, colors=INK, pad=3)
    for edge in ax.spines.values():
        edge.set_color("#c7d1d8")
    if bottom:
        ax.set_xlabel("Velocity offset (km/s)", color=INK, fontsize=9)


def limits(d):
    y = np.r_[d.residual, d.delta, 0.]
    pad = .12*np.ptp(y)
    return y.min()-pad, y.max()+pad


def plot():
    ab = pd.concat([pd.read_csv(f"mceg/evidence/{n}_samples.csv")
                    for n in ["falsify", "crossH", "crossK"]]).rename(columns={"W2024": "delta"})
    t6 = pd.read_csv("mceg/evidence/t6check_profiles.csv")
    t6 = t6[(t6.teff == 1100) & (t6.prediction == "W2024")]
    fig = plt.figure(figsize=(11.6, 12.6), facecolor="white")
    fig.text(.042, .958, "Water line corrections across two bands", color=INK,
             fontsize=20, weight="bold")
    fig.text(.043, .935, "The same upper-state energy change predicts both rows of each group.",
             color=INK, fontsize=11)
    fig.legend([Line2D([], [], color=BLUE, lw=.9, marker=".", ms=6),
                Line2D([], [], color=ORANGE, lw=2)],
               ["Observed flux − reference model", "Predicted change in flux"],
               loc="center left", bbox_to_anchor=(.034, .908), ncol=2, frameon=False, fontsize=10)
    for j, title in enumerate(["Luhman 16A", "Luhman 16B", "2MASS J0817−6155  /  T6"]):
        fig.text(.325+.257*j, .873, title, ha="center", color=INK, fontsize=11, weight="bold")
    for k, (level, shift, group) in enumerate(GROUPS):
        top = .853-.248*k
        fig.text(.043, top-.006, f"H₂O    ·    upper state {level}    ·    ΔE = {shift} cm⁻¹",
                 color=INK, weight="bold", fontsize=10)
        for i, (target, lower) in enumerate(group):
            y = top-.111-.104*i
            d = ab[ab.target == target]
            row = t6[t6.target == target]
            assert set(d.component) == set("AB") and len(row) > 12
            label = f"{target:.5f} µm" + (" *" if target == 2.05458 else "")
            fig.text(.043, y+.053, label, fontsize=10, weight="bold", color=INK)
            fig.text(.043, y+.036, f"Lower {lower}", fontsize=9, color=BLUE)
            for j, a in enumerate([d[d.component == "A"], d[d.component == "B"], row]):
                ax = fig.add_axes([.219+.257*j, y, .213, .092])
                panel(ax, a, limits(d if j < 2 else row), i == 1 and k == 2)
    notes = [
        "Each row shares a flux scale across A and B. The T6 column uses its own scale and the 1100 K Bobcat model.",
        "Amplitudes are fixed. Gaps mark missing pixels. The 1.78675 µm center combines two lobes. (*) Outside Table 4.",
        "The 2.02351 and 1.48459 µm predictions include blends. State 289313 relies on one virtual W2024 link.",
        "The T6 profiles show amplitude errors and a large offset at 2.05458 µm. They provide a limited check on the shapes.",
        "Spectra from Ishikawa et al. (2025) and Tannock et al. (2022). State numbers refer to POKAZATEL.",
    ]
    for i, note in enumerate(notes):
        fig.text(.043, .082-i*.015, note, color=INK, fontsize=9)
    fig.savefig("pairs.png", dpi=165)
    fig.savefig("pairs.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    plot()
