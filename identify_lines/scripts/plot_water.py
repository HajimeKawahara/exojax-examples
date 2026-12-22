"""Compare two H-band residuals with the fixed W2024 line corrections."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot():
    root = Path(__file__).resolve().parents[1]
    data = pd.read_csv(root / "mceg/evidence/pinH_samples.csv")
    ink, teal, muted = "#163347", "#00796e", "#617989"
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 5.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.10, right=.98, top=.86, bottom=.22, wspace=.09, hspace=.13)
    for j, wave in enumerate((1.52085, 1.798287)):
        kind = ("Table 4", "Companion line")[j]
        axes[0, j].set_title(f"{kind}   ·   {wave} µm", loc="left", color=ink,
                             weight="bold", fontsize=13, pad=12)
        for i, star in enumerate("AB"):
            ax = axes[i, j]
            d = data[(data.target == wave) & (data.component == star)]
            assert not d.empty and d.level.eq(153353).all() and d.v.is_monotonic_increasing
            ax.axhline(0, color="#a8bbc4", linewidth=.9)
            for _, part in d.groupby((d.v.diff() > 3).cumsum()):
                ax.plot(part.v, part.endpoints, color=teal, lw=2.6, label="W2024 prediction")
            for clear, group in d.groupby(d.trans >= .85):
                ax.scatter(group.v, group.residual, s=17, zorder=3,
                           facecolors=ink if clear else "white",
                           edgecolors="white" if clear else muted,
                           linewidths=.6 if clear else 1,
                           label="Observed residual" if clear else "Transmission < 85%")
            ax.text(.035, .84, f"Luhman 16{star}", transform=ax.transAxes,
                    fontsize=10.5, color=ink, weight="bold")
            ax.set(xlim=(-51, 51), ylim=(-.095, .19), xticks=[-40, -20, 0, 20, 40],
                   yticks=[-.05, 0, .05, .10, .15])
            ax.tick_params(colors=muted, length=0, pad=5)
            ax.spines[:].set_visible(False)
            ax.set_facecolor("#f2f6f7")
    fig.supylabel("Relative flux difference", x=.015, color=ink, fontsize=11)
    fig.supxlabel("Velocity from each window center (km/s)", y=.10, color=ink, fontsize=11)
    handles, labels = axes[0, 1].get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    fig.legend(by_label.values(), by_label.keys(), ncol=3, loc="lower center",
               frameon=False, labelcolor=ink)
    dest = root / "figures/water.svg"
    dest.parent.mkdir(exist_ok=True)
    fig.savefig(dest, metadata={"Date": None})
    dest.write_text("".join(line.rstrip() + "\n" for line in dest.read_text().splitlines()))


if __name__ == "__main__":
    plt.rcParams["svg.hashsalt"] = "Luhman16AB"
    plot()
