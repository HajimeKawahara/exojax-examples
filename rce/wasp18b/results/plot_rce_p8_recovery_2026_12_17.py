"""Plot the two measured recovery paths and a constrained linear comparison."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


STUDY = Path(__file__).resolve().parents[1]/"mceg/studies/wasp18b"


def measurements():
    contract = yaml.safe_load((STUDY/"inference.yaml").read_text())
    paths = {a["source"]: a["sha256"] for e in contract["evidence"] for a in e["artifacts"]}

    def read(key):
        source = STUDY/(key+".json")
        raw = source.read_bytes()
        if sha256(raw).hexdigest() != paths["mceg/studies/wasp18b/"+source.name]:
            raise ValueError(source)
        return json.loads(raw)

    fit, check = read("local_recovery"), read("recovery_loss")
    trial, = [t for t in fit["tests"] if t["noise"] == "supplied"]
    runs = trial["runs"]
    if not (len(runs) == 2 and fit["layers"] == 122 and fit["truth"] == check["truth"]
            and all(r["parameters"] == d["point"] for r, d in zip(runs, check["tests"], strict=True))):
        raise ValueError("Different recovery endpoints")
    return np.array(fit["truth"]), runs, check["tests"][0]


def plot(truth, runs, loss, output):
    ink, green, blue, rust = "#15324a", "#007367", "#46509e", "#a83c18"
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "text.color": ink, "axes.labelcolor": ink, "axes.edgecolor": "#8f9eaa",
                         "xtick.color": ink, "ytick.color": ink})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.6, 5.5))
    fig.subplots_adjust(left=.086, right=.97, top=.742, bottom=.22, wspace=.27)
    fig.text(.026, .909, "How much does the known C/O change the fit?", size=18, weight="bold")
    fig.text(.026, .846, "WASP-18b    /    Synthetic data    /    122 layers    /    One noise draw in 121 bins",
             size=11, color="#496074")
    for ax, title in zip((a, b), ("A    Measured parameter paths", "B    Cost of imposing the injected C/O")):
        ax.set_title(title, loc="left", weight="bold", size=12, pad=12)
        ax.set_xlabel("Carbon-to-oxygen ratio")
        ax.set_xlim(.195, .523)
        ax.grid(axis="y", color="#e3e8ed", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    ref = loss["chi_square"]
    for i, run in enumerate(runs, 1):
        path = [v for v in run["history"] if v["accepted"]]
        m, c = np.array([r["point"][:2] for r in path]).T
        chi = np.array([r["chi_square"] for r in path])
        if not (np.all((.195 < c) & (c < .523)) and np.all((-.12 < m) & (m < .385))
                and np.all((-1.15 < chi-ref) & (chi-ref < 22.0))):
            raise ValueError("Path outside plotting region")
        style = dict(marker="o" if i == 1 else "s", markersize=5, color=green if i == 1 else blue,
                     markerfacecolor=green if i == 1 else "white")
        a.plot(c, m, label=f"Start {i}", lw=1.5, **style)
        b.plot(c, chi-ref, ls="none", **style)
    a.set_ylabel("Log metal scale (base 10)")
    a.set_ylim(-.12, .385)
    a.scatter(truth[1], truth[0], s=144, marker="*", color=rust, label="Injection", zorder=4)
    a.legend(loc="lower left", frameon=False, fontsize=9.5)
    a.annotate("Fit 1", runs[0]["parameters"][1::-1], xytext=(-48, 0), textcoords="offset points",
               ha="right", va="center", weight="bold", arrowprops=dict(arrowstyle="->", color=ink))
    x = np.linspace(.212, .51, 200)
    center = runs[0]["parameters"][1]+runs[0]["history"][-1]["correction"][1]
    profile = ((x-center)/loss["c_o_std"])**2-loss["projected_norm"]**2
    b.plot(x, profile, color=ink, lw=1.6, ls="--", zorder=1)
    b.annotate("Linear minimum\nfrom fit 1", xy=(x[60], profile[60]), xytext=(.359, 11.5),
               color=ink, ha="center", arrowprops=dict(arrowstyle="->", color=ink))
    b.set_ylabel("Change in chi square from fit 1")
    b.set_ylim(-1.15, 22.0)
    bottom, top = loss["feasible_nonlinear"], loss["linear_minimum"]
    b.plot([truth[1]]*2, [bottom, top], color=rust, lw=1.3, zorder=2)
    for value, marker, title in ((top, "o", "Linear"), (bottom, "*", "Measured")):
        b.scatter(truth[1], value, s=120 if marker == "*" else 50, marker=marker, color=rust, zorder=4)
        b.annotate(f"{title}  {value:.2f}", (truth[1], value), color=rust, weight="bold",
                   xytext=(10, 0), textcoords="offset points", va="center")
    fig.text(.026, .055, "Points show accepted optimization steps. The injection gives an upper bound on the best nonlinear cost "
             "at the known C/O.", size=10)
    with output.open("xb") as out:
        fig.savefig(out, format="png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    plot(*measurements(), parser.parse_args().output)
