"""Show the contribution of seven H₂S lines to the 1.98139 µm blend."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot():
    root = Path(__file__).resolve().parents[1]
    sample = pd.read_csv(root / "figures/h2s_profile.csv")
    dates = pd.read_csv(root / "mceg/evidence/contrast_dates.csv")
    days = pd.to_datetime(dates.civil, format="%Y%m%d")
    assert days.is_monotonic_increasing and days.nunique() == len(dates) == 20

    # rr_science.test stores the deletion response divided by transmission and contrast.
    wave = 1.98139 * np.exp(sample.v / 299792.458)
    without = sample.base + sample.no_seven * sample.tr.clip(lower=.05) * sample.contrast
    ink, teal, rust, muted = "#163347", "#00796e", "#b5501b", "#617989"
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10.6, 6.2), height_ratios=(1.55, 1))
    fig.subplots_adjust(left=.095, right=.98, top=.91, bottom=.12, hspace=.64)
    for ax in (top, bottom):
        ax.spines[:].set_visible(False)
        ax.set_facecolor("#f2f6f7")
        ax.tick_params(colors=muted, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="white", lw=1.4)
    top.set_title("H₂S in the 1.98139 µm blend", loc="left", weight="bold", color=ink, pad=12)
    top.set_title("Luhman 16A + B   ·   21 Apr 2018", loc="right", color=muted, fontsize=11, pad=12)
    top.fill_between(wave, sample.base, without, color="#f7d3b6")
    top.vlines(1.98139, .70, .85, color=muted, linestyle=":", lw=1.4)
    top.text(1.98139, .665, "1.98139 µm", ha="center", color=muted)
    top.scatter(wave, sample.raw, s=23, c=ink, edgecolor="white", lw=.7, zorder=3,
                label="Observed spectrum")
    top.plot(wave, sample.base, color=teal, lw=2.5, label="Model with seven H₂S lines")
    top.plot(wave, without, color=rust, ls="--", lw=2, label="Same model without them")
    top.set(xlim=(1.9811, 1.98165), ylim=(.625, 1.025), yticks=[.7, .8, .9, 1])
    top.ticklabel_format(axis="x", useOffset=False)
    top.set_xlabel("Vacuum rest wavelength (µm)", labelpad=7, color=ink, fontsize=11)
    top.set_ylabel("Relative flux", labelpad=12, color=ink, fontsize=11)
    top.legend(loc="lower left", frameon=False, labelcolor=ink, borderaxespad=1)

    bottom.set_title("Fit improvement from keeping the seven lines", loc="left",
                     weight="bold", color=ink, pad=12)
    bottom.set_title("Transmission ≥ 85%", loc="right", color=muted, fontsize=11, pad=12)
    months = days.dt.to_period("M")
    x = np.arange(len(days)) + .6 * pd.factorize(months)[0]
    bottom.bar(x, dates.sulfide, color=teal, width=.69)
    bottom.set(xlim=(x[0]-.8, x[-1]+.8), ylim=(0, 10), yticks=[0, 5, 10])
    bottom.set_xticks(x, days.dt.day)
    bottom.set_ylabel("Median fit gain", labelpad=14, color=ink, fontsize=11)
    for month in months.unique():
        bottom.text(x[months == month].mean(), -.31, month.strftime("%b %Y"),
                    transform=bottom.get_xaxis_transform(), ha="center", color=ink, weight="bold")
    dest = root / "figures/h2s.svg"
    fig.savefig(dest, metadata={"Date": None})
    dest.write_text("".join(line.rstrip() + "\n" for line in dest.read_text().splitlines()))


if __name__ == "__main__":
    plt.rcParams["svg.hashsalt"] = "Luhman16AB"
    plot()
