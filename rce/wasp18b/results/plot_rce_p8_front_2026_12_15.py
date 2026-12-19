"""Plot the local turn and the two independently certified C482 profiles."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/"mceg/studies/wasp18b"


def read(path, digest):
    content = (ROOT/path).read_bytes()
    if sha256(content).hexdigest() != digest:
        raise ValueError(path)
    return json.loads(content)


def data():
    contract = yaml.safe_load((STUDY/"contract.yaml").read_text())
    paths = {a["source"]: a["sha256"] for e in contract["evidence"] for a in e["artifacts"]}
    turn, front = (read(p, paths[p]) for p in ("mceg/studies/wasp18b/turn.json", "mceg/studies/wasp18b/front.json"))
    if not (front["all_verified"] and turn["all_verified"] and front["parameters"] == turn["parameters"]
            and turn["model_sha256"] == front["model_sha256"] and turn["native_roots"] == 6):
        raise ValueError("Different models or unverified profiles")
    profiles = []
    for suffix in ("_a_c450.json", "_shared_a.json", "_b_c482.json"):
        name, = (s for s in front["archive"] if s.endswith(suffix))
        d = read(name, front["archive"][name])
        p = np.asarray(d["pressure_nodes_bar"])*1.e6
        state = d["points"][0] if "points" in d else d
        t = np.array([*state["native_state"]["temperature"], state["native_state"]["bottom_temperature"]])
        if d["fixed_parameters"] != front["parameters"] or not state["native_state"]["converged"]:
            raise ValueError("Different forcing or missing equilibrium")
        profiles.append((p, t))
    np.testing.assert_array_equal(profiles[1][0], profiles[2][0])
    high = max(abs(profiles[1][1]-profiles[2][1]))
    np.testing.assert_allclose(high, front["comparison"]["separation_from_B_K"])
    return turn["comparison"], profiles, high


def draw(output):
    turn, profiles, high = data()
    ink, purple, green, gold = "#172e42", "#6553a2", "#00796d", "#b84a12"
    plt.rcParams.update({"font.size": 10, "axes.labelcolor": ink, "text.color": ink,
                         "xtick.color": ink, "ytick.color": ink, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#9baab5"})
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.7, 5.35), gridspec_kw={"width_ratios": [1, 1.18]})
    fig.subplots_adjust(left=.091, right=.977, top=.75, bottom=.225, wspace=.31)
    fig.text(.026, .915, "Where the sharp temperature drop occurs matters", weight="bold", size=18)
    fig.text(.026, .854, "WASP-18b    /    Corrected opacity model    /    Fixed elemental abundances    /    "
             "Pressure increases into the atmosphere", color="#475b6d", size=10.5)
    for ax, title in ((a, "A    Local turn near node 169"), (b, "B    Same irradiation, two C482 solutions")):
        ax.set_title(title, loc="left", weight="bold", size=12, pad=12)
        ax.grid(axis="y", color="#e3e8ed", lw=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=3)
    x, y = np.array(turn["temperature_K"]), 100*np.asarray(turn["relative_change"])
    idx = np.argsort(x[:5])
    a.plot(x[idx], y[idx], color=purple, lw=1.4, marker="o", ms=6, zorder=2)
    a.scatter(x[-1], y[-1], s=114, facecolor="none", edgecolor=purple, lw=1.2, zorder=3)
    a.axhline(0., linestyle="--", color=ink)
    a.text(2311.6, -.0034, "Requested irradiation", ha="center")
    a.annotate("", (2311.68, -.0045), (2311.68, y.max()+.0006),
               arrowprops={"arrowstyle": "<->", "color": purple})
    a.text(2312.1, -.014, f"{abs(y.max()):.5f}% below\nthe request", color=purple, va="center")
    a.set(xlim=(2303.5, 2319.7), ylim=(-.04, .0015), xticks=[2305, 2310, 2315],
          xlabel="Temperature at node 169 (K)", ylabel="Irradiation change (%)")
    a.annotate("Return at fixed irradiation", xy=(x[-1], y[-1]), xytext=(2304., -.018),
               arrowprops={"arrowstyle": "->", "color": purple, "lw": 1,
                           "connectionstyle": "arc3,rad=0.28"}, color=purple, size=9.1)
    labels = ("A, 450 layers", "Shifted, 482", "B, 482")
    for (p, t), label, c, marker, ls in zip(profiles, labels, ("#657487", green, gold),
                                            ("s", "o", "^"), ("--", "-", "-")):
        b.plot(p, t, ls, marker=marker, ms=4, lw=1.8, color=c, label=label)
    b.set(xlim=(129, 139), ylim=(2060, 3070), xlabel="Pressure (µbar)", ylabel="Temperature (K)")
    b.legend(frameon=False, loc="upper right", fontsize=8.8, handlelength=2.1)
    p, u = profiles[1]
    v = profiles[2][1]
    k = np.argmax(abs(v-u))
    b.annotate("", (p[k], u[k]+18), (p[k], v[k]-18), arrowprops={"arrowstyle": "<->", "color": ink})
    b.text(p[k]+.17, .5*(u[k]+v[k]), f"{high:.0f} K", weight="bold", va="center", size=10)
    fig.text(.026, .08, "The local scan misses the requested value. Shifting the initial drop by one layer recovers a separate solution there.",
             size=10)
    fig.text(.026, .031, "MCEG     wasp18b.corrected     /     turn.json     /     front.json     •     The two original A attempts on C482 did not converge.",
             color="#536778", size=9)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=175, facecolor="white")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    draw(parser.parse_args().output)
