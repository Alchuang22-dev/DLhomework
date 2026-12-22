"""Plot the four DPO metrics from the saved Part Three run01 history."""
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "hw3/code/outputs/part_three/run01"


def main():
    rows = json.loads((RUN / "dpo.json").read_text())["history"]
    train = [r for r in rows if "loss" in r]
    valid = [r for r in rows if "val_loss" in r]
    steps = [r["step"] for r in train]
    checks = [r["step"] for r in valid]
    if steps != list(range(1, 501)) or checks != [0, 125, 250, 375, 500]:
        raise ValueError("Expected 500 DPO updates and five validation measurements.")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.05))
    fig.subplots_adjust(left=.077, right=.974, bottom=.145, top=.904, wspace=.24, hspace=.58)
    window = 25
    for i, key in enumerate(("loss", "accuracy")):
        tr, va = axes[i]
        raw = [r[key] for r in train]
        smooth = [mean(raw[j-window:j]) for j in range(window, len(raw)+1)]
        if key == "loss":
            tr.plot(steps, raw, lw=.5, color="#ABC6DC")
            tr.set_ylim(-.05, 3.05)
            tr.set_yticks([0, 1, 2, 3])
            va.set_ylim(.42, .72)
            va.set_yticks([.45, .50, .55, .60, .65, .70])
        else:
            # Two pairs per step give only three possible batch accuracies.
            tr.scatter(steps, raw, s=1.6, color="#97B9D6", linewidths=0)
            for ax in (tr, va):
                ax.set_ylim(-.05, 1.05)
                ax.set_yticks([0, .25, .50, .75, 1])
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        tr.plot(steps[window-1:], smooth, lw=1.15, color="#174E82")
        va.plot(checks, [r["val_"+key] for r in valid], lw=1.2, color="#BA5116",
                marker="o", markersize=3.5)
        for ax, stage in zip((tr, va), ("Training", "Validation")):
            ax.set_title(f"{stage} {key}", fontsize=9, pad=4)
            ax.set_xlim(-14, 514)
            ax.set_xticks(checks)
            ax.tick_params(length=2.5, width=.6, pad=2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#D9DFE5", linewidth=.5)
    fig.supxlabel("Optimizer update", fontsize=8, y=.015)
    fig.savefig(HERE / "fig_dpo.pdf")
    fig.savefig(HERE / "fig_dpo.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
