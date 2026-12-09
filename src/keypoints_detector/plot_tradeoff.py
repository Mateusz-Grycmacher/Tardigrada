"""The README charts of the approaches of the app, on the GPU and on the CPU (ONNX Runtime):
- median biomass error against the time per photo (at the mean number of tardigrades of the benchmark photos), for the
  test photos of dataset_270 and of the annotated internet photos (other microscopes);
- the time of each test photo against the number of tardigrades found in it, with a least-squares line: detection once
  per photo plus the keypoint model once per tardigrade (YOLO26-pose: one pass, about the same time for any number).
Only published sets: the mosaics (dataset_537) are internal and never shown.

The errors come from evaluate_sets.py (YOLO26 + the keypoint model on the YOLO boxes), the times from benchmark.py:

    python plot_tradeoff.py --eval ../../results/issue25/test/evaluation.json \\
        --bench ../../results/release/benchmark_4threads.json ../../results/release/dinov2/benchmark_4threads.json \\
        --models yolo=newHRNet:YOLO26-pose hrnet=newHRNet:"YOLO26 + HRNet" dinov2=dinoB2:"YOLO26 + HRNet" \\
        -o ../../images/biomass_error_vs_speed.png --scaling_out ../../images/time_vs_tardigrades.png
"""
import json
from argparse import ArgumentParser
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter  # noqa: E402

LABELS = {"yolo": "YOLO26-pose", "hrnet": "YOLO26 + HRNet", "dinov2": "YOLO26 + DINOv2"}
SETS = {"270_test": ("dataset_270 test", "#257de0", "o"),  # categorical slots 1, 2 of the dataviz reference palette
        "web_test": ("internet photos test (other microscopes)", "#f47230", "s")}
BACKENDS = {"gpu": "GPU (RTX 3060 Laptop)", "cpu-onnx": "CPU, ONNX Runtime (4 threads, Ryzen 7 5800H)"}
MODEL_COLORS = {"yolo": "#257de0", "hrnet": "#f47230", "dinov2": "#00b894"}  # dataviz reference slots 1-3
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
MAX_TARDIGRADES = 50


def load_bench(paths):
    """{(model, backend): benchmark result}: benchmark.py JSON files; the top-down approach (yolo_hrnet) run with a
    DINOv2 model (--hrnet dinov2_best.pth) is DINOv2."""
    times = {}
    for path in paths:
        for key, r in json.loads(Path(path).read_text()).items():
            if "error" in r:
                continue
            approach, backend = key.split("/")
            if approach == "yolo_hrnet":
                approach = "dinov2" if any("dinov2" in m for m in r["models"]) else "hrnet"
            times[(approach, backend)] = r
    return times


def style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK_2,
                         "ytick.color": INK_2, "font.family": "DejaVu Sans"})


def clean(ax, title):
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(True, which="major", color=GRID, linewidth=1)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot(errors, bench, out):
    style()
    times = {key: r["mean_s"] for key, r in bench.items()}
    per_photo = next(iter(bench.values()))["objects_per_photo"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (backend, title) in zip(axes, BACKENDS.items()):
        models = sorted((m for m in LABELS if (m, backend) in times), key=lambda m: times[(m, backend)])
        x = [times[(m, backend)] for m in models]
        for split, (name, color, marker) in SETS.items():
            y = [100 * errors[(m, split)] for m in models]
            ax.plot(x, y, color=color, linewidth=2, marker=marker, markersize=8, markeredgecolor="white",
                    markeredgewidth=2, label=name, zorder=3)
        for m, xi in zip(models, x):  # one label per model, above its highest point
            top = max(100 * errors[(m, split)] for split in SETS)
            ax.annotate(LABELS[m], (xi, top), xytext=(4, 9), textcoords="offset points", ha="left", fontsize=9,
                        color=INK)
        ax.set_xscale("log")
        clean(ax, title)
        ax.set_xlabel(f"time per photo with {per_photo:.0f} tardigrades, s (log scale)")
        ax.grid(True, which="minor", axis="x", color=GRID, linewidth=0.5)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo / 1.3, hi * 2.4)  # room for the label of the slowest model
        ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50) if lo / 1.3 <= t <= hi * 2.4]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    axes[0].set_ylabel("median biomass error, %")
    axes[0].set_ylim(0, 1.18 * 100 * max(errors.values()))  # room for the labels of the top points
    axes[0].legend(frameon=False, loc="lower left", labelcolor=INK)
    fig.suptitle("Biomass error and speed of the approaches", x=0.01, ha="left", fontsize=12,
                 color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    return out


def stage_times(r):
    """(s per photo, s per tardigrade): detection and keypoint stages of a top-down approach; one pass of YOLO26-pose
    counted per photo."""
    if "keypoints_s" in r:
        return r["detection_s"], r["keypoints_s"] / r["objects_per_photo"]
    return r["mean_s"], 0.0


def fit_line(r):
    """(s per photo, s per tardigrade): a least-squares line through the times of the photos (benchmark.py
    per_photo), else the measured stages."""
    if len(r.get("per_photo", [])) >= 3:
        n, t = np.array(r["per_photo"], dtype=float).T
        each, photo = np.polyfit(n, t, 1)
        return photo, each
    return stage_times(r)


def plot_scaling(bench, out):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, (backend, title) in zip(axes, BACKENDS.items()):
        top = 0
        for m in LABELS:
            if (m, backend) not in bench:
                continue
            r = bench[(m, backend)]
            if r.get("per_photo"):
                n, t = np.array(r["per_photo"], dtype=float).T
                ax.scatter(n, t, s=22, color=MODEL_COLORS[m], edgecolors="white", linewidths=0.8, alpha=0.9,
                           zorder=4)  # one photo each
                top = max(top, n.max())
            photo, each = fit_line(r)
            x = np.array([0, max(top, MAX_TARDIGRADES) * 1.04])  # to the right edge of the axes
            ax.plot(x, photo + each * x, color=MODEL_COLORS[m], linewidth=2, zorder=3)
            ax.annotate(LABELS[m], (x[-1], photo + each * x[-1]), xytext=(-4, 6), textcoords="offset points",
                        ha="right", fontsize=9, color=INK)
        clean(ax, title)
        ax.set_xlim(0, max(top, MAX_TARDIGRADES) * 1.04)  # the dots of the photo with the most tardigrades whole
        ax.set_ylim(0, ax.get_ylim()[1] * 1.08)  # room for the label of the top line
        ax.set_xlabel("tardigrades found in the photo")
    axes[0].set_ylabel("time per photo, s")
    fig.suptitle("Time per photo against the number of tardigrades (dots: test photos; lines: least-squares fit)",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out, dpi=150, facecolor="white")
    return out


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--eval", required=True, help="evaluation.json of evaluate_sets.py")
    parser.add_argument("--bench", nargs="+", required=True, help="benchmark*.json of benchmark.py")
    parser.add_argument("--models", nargs="+", required=True,
                        help="<yolo|hrnet|dinov2>=<model name in evaluate_sets>:<approach>")
    parser.add_argument("-o", "--out", default="biomass_error_vs_speed.png")
    parser.add_argument("--scaling_out", default=None, help="also the chart of the time against the tardigrades")
    args = parser.parse_args()
    evaluation = json.loads(Path(args.eval).read_text())
    errors = {}
    for spec in args.models:
        key, source = spec.split("=", 1)
        model, approach = source.split(":", 1)
        for split in SETS:
            errors[(key, split)] = evaluation[split][model][approach]["metrics"]["mass_mdape"]
    bench = load_bench(args.bench)
    print(plot(errors, bench, args.out))
    if args.scaling_out:
        print(plot_scaling(bench, args.scaling_out))
        for (m, backend), r in sorted(bench.items()):
            photo, each = fit_line(r)
            print(f"{LABELS[m]} / {backend}: {photo:.3f} s per photo + {1000 * each:.0f} ms per tardigrade")
