"""Rebuild the 7.04-inch figure using the three local CSVs.

    python supplement.py

Optional re-extraction from the RTX 6000D evidence bundle:

    python supplement.py --source /path/to/evidence

Requires Matplotlib 3.8+ and a Times-compatible font. Data are taken from
recorded runs only. The source files and outputs are relative to this script.
"""
from argparse import ArgumentParser
import csv
import json
from math import isclose
from pathlib import Path
from statistics import geometric_mean, median

import matplotlib as mpl

mpl.use("Agg")
from matplotlib import pyplot as plt


HERE = Path(__file__).resolve().parent
INPUTS = {"autumn": ("Q4", 420), "eegcheck": ("EEG A", 96), "eegnext": ("EEG B", 96)}
METHODS = {"cuVSflat": "Flat", "cuVSrange": "Dense", "cuVSflat+Sieve": "Flat+S",
           "Strip7": "Strip-7"}
DESIGN = {"cold": ("Flat", "Dense", "Strip-7"), "fresh": ("Flat", "Flat+S", "Strip-7")}
CHANNELS = [4, 8, 16, 32, 64]


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def trials(file):
    return [r for r in map(json.loads, file.read_text(encoding="utf-8").splitlines())
            if r["rep"] > 0]


def extract(root):
    latency, reuse, speedups = [], [], []
    for key, (name, size) in INPUTS.items():
        for scope, path in (("cold", root / "main/cold" / f"{key}_{size}x{size}.jsonl"),
                            ("fresh", root / "fresh" / f"{key}.jsonl")):
            records = trials(path)
            for method, label in METHODS.items():
                if label not in DESIGN[scope]:
                    continue
                times = []
                for rep in range(1, 6):
                    batch = [r for r in records if r["method"] == method and r["rep"] == rep]
                    assert all(r["dataset"] == key and r["nx"] == size for r in batch)
                    if scope == "fresh":
                        assert [r["batch"] for r in batch] == list(range(6))
                        assert all(r["hi"] - r["lo"] == size // 6 for r in batch)
                    else:
                        assert len(batch) == 1
                    # In fresh each batch's total excludes the one-time source build.
                    times.append(sum(r["total"] for r in batch))
                latency.append(dict(scope=scope, dataset=name, method=label, seconds=median(times)))
        if key != "autumn":
            records = trials(root / "depth" / f"{key}.jsonl")
            for r in range(1, 13):
                def cumulative(method):
                    times = [z["cumulative"] for z in records if z["method"] == method
                             and z["uses"] == r]
                    assert len(times) == 5
                    return median(times)
                reuse.append(dict(dataset=name, executions=r, strip7_s=cumulative("Strip7"),
                                  packet_sieve_s=cumulative("PacketSieve")))
    multi = root / "multigpu/out"
    cells = read_csv(multi / "cells.csv")
    aggregate = read_csv(multi / "aggregate.csv")
    for C in CHANNELS:
        points = [p for p in cells if int(p["C"]) == C]
        assert len(points) == 20
        ref, = [p for p in aggregate if int(p["C"]) == C and p["case"] == "all"]
        ratios = {}
        for scope in ["filter", "total"]:
            # Each per-condition value is a median of four timed trials.
            speed = geometric_mean(float(p[f"allclose_{scope}_ns"]) /
                                   float(p[f"close_{scope}_ns"]) for p in points)
            assert isclose(speed, float(ref[f"{scope}_speedup"]), rel_tol=1e-12)
            ratios[scope] = speed
        speedups.append(dict(channels=C, **ratios))
    save_csv("latency.csv", latency)
    save_csv("reuse.csv", reuse)
    save_csv("channels.csv", speedups)


BLUE, RED, TEAL = "#205377", "#BB4C1B", "#167864"
INK, FRAME, GRID = "#171B1B", "#484947", "#C9CAC6"
W, H = 506.88, 112.0  # PDF points
BASE, TOP = 21.5, 87.0
MARKERS = {
    "Flat": ("o", BLUE, BLUE, 3.25),
    "Dense": ("D", RED, "white", 3.20),
    "Flat+S": ("^", RED, "white", 3.85),
    "Strip-7": ("s", TEAL, TEAL, 3.40),
}


def style():
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "STIXGeneral", "DejaVu Serif"],
        "font.size": 7.5, "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": FRAME,
        "axes.linewidth": .50, "axes.axisbelow": True, "axes.labelsize": 7.8,
        "axes.labelpad": 1.4, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0,
        "xtick.major.width": .48, "ytick.major.width": .48,
        "xtick.major.pad": 1.9, "ytick.major.pad": 2.3,
        "grid.color": GRID, "grid.linewidth": .38,
        "legend.fontsize": 7.4, "legend.frameon": False,
        "legend.columnspacing": 1.15, "legend.handletextpad": .40,
        "legend.borderpad": 0, "legend.borderaxespad": 0,
    })


def panel(fig, left, width, title, x):
    axis = fig.add_axes([left/W, BASE/H, width/W, (TOP-BASE)/H])
    fig.text(x/W, (H-5.7)/H, title, fontsize=8.4, weight="bold", va="center")
    return axis


def legend(ax, handles, labels, length=.74, center=.5):
    ax.legend(handles, labels, ncols=len(labels), loc="center", handlelength=length,
              bbox_to_anchor=(center, 1 + 7.1/(TOP-BASE)))


def latency(ax, data, scope):
    names = [v[0] for v in INPUTS.values()]
    methods = DESIGN[scope]
    limits, ticks = ((1.26, [0, .3, .6, .9, 1.2]) if scope == "cold"
                     else (2.13, [0, .5, 1, 1.5, 2]))
    ax.set(xlim=(0, limits), ylim=(-.5, 2.5))
    ax.set_xticks(ticks, [f"{v:g}" for v in ticks])
    ax.set_yticks([2, 1, 0], names)
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(axis="x")
    ax.axhspan(.5, 1.5, fc="#F1F2EF", ec="none", zorder=0)
    handles = []
    for i, method in enumerate(methods):
        symbol, color, face, size = MARKERS[method]
        x = [data[scope, dataset, method] for dataset in names]
        y = [2 - j + .292 * (1-i) for j in range(3)]
        ax.hlines(y, 0, x, color=color, lw=.78)
        artist, = ax.plot(x, y, ls="none", marker=symbol, ms=size, mec=color, mew=.78, mfc=face)
        handles.append(artist)
        for yi, value in zip(y, x):
            ax.text(1.04, yi, f"{value:.3f}", va="center", ha="left", fontsize=7.1,
                    transform=ax.get_yaxis_transform())
    legend(ax, handles, methods)
    ax.set_xlabel("Total time (s)" if scope == "cold" else "Service time (s)")


def crossover(ax, data):
    ax.set(xlim=(.35, 12.65), ylim=(-1.14, 1.38))
    ax.set_xticks([1, 3, 5, 7, 8, 10, 12])
    ax.set_yticks([-1, -.5, 0, .5, 1], ["−1", "−0.5", "0", "0.5", "1"])
    ax.grid(axis="y")
    ax.axhspan(-1.14, 0, fc="#EDF5F1", ec="none", zorder=0)
    ax.axhline(0, color=FRAME, lw=.62)
    ax.get_xticklabels()[4].set_weight("bold")
    handles = []
    for i, (name, color, face) in enumerate([("EEG A", BLUE, BLUE), ("EEG B", RED, "#F9DEC8")]):
        series = sorted((int(p["executions"]), float(p["packet_sieve_s"])-float(p["strip7_s"]))
                        for p in data if p["dataset"] == name)
        assert [x for x, y in series if y < 0] == list(range(8, 13))
        bars = ax.bar([x + .2*(2*i-1) for x, _ in series], [y for _, y in series],
                      width=.355, ec=color, fc=face, lw=.52)
        handles.append(bars)
    legend(ax, handles, ["EEG A", "EEG B"], length=1)
    ax.text(12.15, .75, "Strip-7 faster", ha="right", va="center", fontsize=7.2)
    ax.text(.87, -.77, "Packet+S faster", ha="left", va="center", fontsize=7.2)
    ax.set_ylabel("Packet+S − Strip-7 (s)")
    ax.set_xlabel("Executions per build")


def channels(ax, data):
    assert [int(r["channels"]) for r in data] == CHANNELS
    ax.set_xlim(-.27, 5.27)
    ax.set_ylim(.96, 1.873)
    ax.set_xticks(range(5), CHANNELS)
    ax.set_yticks([1, 1.2, 1.4, 1.6, 1.8])
    ax.grid(axis="y")
    ax.axhline(1, lw=.7, color=FRAME, ls=(0, (3, 2)))
    total, = ax.plot(range(5), [float(r["total"]) for r in data], color=RED,
                     ls=(0, (3, 1.8)), lw=.96, marker="s",
                     mfc="white", mew=.8, ms=4.1)
    filt, = ax.plot(range(5), [float(r["filter"]) for r in data], color=BLUE,
                    lw=.96, marker="o", mew=.55, ms=2.95)
    for key, color in [("filter", BLUE), ("total", RED)]:
        v = float(data[-1][key])
        ax.annotate(f"{v:.2f}", xy=(4, v), xytext=(4, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=7.1, color=color,
                    bbox=dict(boxstyle="square,pad=.05", fc="white", ec="none"))
    legend(ax, [filt, total], ["Filter", "Total"], 1.62)
    ax.set_xlabel("Channels")
    ax.set_ylabel("Speedup (×)")


def draw():
    style()
    fig = plt.figure(figsize=(W/72, H/72), dpi=180)
    a = panel(fig, 27.0, 76.0, "(a) Join with build", 2.5)
    b = panel(fig, 155.5, 76.0, "(b) Six fresh batches", 131.5)
    c = panel(fig, 288.0, 95.5, "(c) Repeated EEG joins", 261.5)
    d = panel(fig, 418.0, 86.5, "(d) Hitting set vs. all edges", 393.0)
    values = {(r["scope"], r["dataset"], r["method"]): float(r["seconds"])
              for r in read_csv(HERE / "latency.csv")}
    latency(a, values, "cold")
    latency(b, values, "fresh")
    crossover(c, read_csv(HERE / "reuse.csv"))
    channels(d, read_csv(HERE / "channels.csv"))
    fig.savefig(HERE / "supplement.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(HERE / "supplement.png", dpi=400)
    with mpl.rc_context({"svg.fonttype": "none"}):
        fig.savefig(HERE / "supplement.svg", metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Optional raw evidence folder")
    args = parser.parse_args()
    if args.source:
        extract(args.source)
    draw()
