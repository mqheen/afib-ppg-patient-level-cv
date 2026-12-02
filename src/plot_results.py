"""
Plot results/results.json as a grouped bar chart: patient-level vs
segment-level splitting for each feature set, AUROC and average precision
side by side.

Usage:
    python src/plot_results.py [--results results/results.json]
                               [--out results/leakage.png]
"""

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FEATURE_SETS = ["V1 aggregate", "V2 + irregularity", "demographics only"]
METRICS = [("auroc", "AUROC"), ("average_precision", "Average precision")]
# Okabe-Ito blue and vermillion: distinguishable in light/dark mode and for
# color-blind readers.
COLORS = {"patient": "#0072B2", "segment": "#D55E00"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/results.json")
    ap.add_argument("--out", default="results/leakage.png")
    args = ap.parse_args()

    with open(args.results) as fh:
        payload = json.load(fh)
    by_label = {r["label"]: r for r in payload["results"]}
    prevalence = payload["af_prevalence"]
    # (y value, label) of the dashed reference line on each panel
    refs = {
        "auroc": (0.5, "chance"),
        "average_precision": (prevalence, f"AF rate ({prevalence:.1%})"),
    }

    # Opaque dark-gray text on a white card reads on both GitHub themes
    # because the PNG carries its own background.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True,
                             facecolor="white")
    width = 0.38
    for ax, (key, title) in zip(axes, METRICS):
        for i, split in enumerate(["patient", "segment"]):
            vals = [by_label[f"{fs} | {split}"][key] for fs in FEATURE_SETS]
            xs = [j + (i - 0.5) * width for j in range(len(FEATURE_SETS))]
            bars = ax.bar(xs, vals, width, color=COLORS[split],
                          label=f"{split}-level split")
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=9, color="#222222")
        ref_y, ref_label = refs[key]
        ax.axhline(ref_y, color="#444444", linestyle="--", linewidth=1.2,
                   zorder=3)
        # label sits in the empty strip to the right of the last bar group
        ax.text(2.5, ref_y + 0.012, ref_label, ha="left", va="bottom",
                fontsize=8.5, color="#222222")
        ax.set_title(title, fontsize=12, color="#222222", pad=16)
        ax.set_xticks(range(len(FEATURE_SETS)))
        ax.set_xticklabels(FEATURE_SETS, fontsize=9, color="#222222")
        ax.set_ylim(0, 1.0)
        ax.set_xlim(-0.55, 3.15)
        ax.set_facecolor("white")
        ax.grid(axis="y", color="#dddddd", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors="#222222")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9,
               frameon=False)
    fig.suptitle("Same features, same model: split by patient vs split by segment",
                 fontsize=13, color="#222222")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(args.out, dpi=160, facecolor="white")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
