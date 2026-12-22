"""Rebuild the Part 2 comparison from the two saved run01 logs."""
import json
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "hw3/code/outputs/part_two/run01"


def read_run(name):
    folder = RUN / name
    config = json.loads((folder / "config.json").read_text())
    training = [json.loads(row) for row in (folder / "training.jsonl").read_text().splitlines()]
    validation = json.loads((folder / "validation.json").read_text())
    if [r["step"] for r in training] != list(range(1, 5001)):
        raise ValueError(f"Incomplete training history for {name}")
    if [r["step"] for r in validation] != list(range(0, 5001, 100)):
        raise ValueError(f"Incomplete validation history for {name}")
    steps = [row["step"] for row in validation[1:]]
    losses = [mean(row["loss"] for row in training[i - 100:i]) for i in steps]
    return config, steps, losses, [row["ce"] for row in validation[1:]]


def main():
    models = [
        ("transformer", "Transformer", "#2365A1", "-", "o"),
        ("linear", "Recurrent linear attention", "#BA5116", "--", "s"),
    ]
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": 0.6})
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.32))
    fig.subplots_adjust(left=.09, right=.975, bottom=.21, top=.74, wspace=.27)
    reference = None
    for key, label, color, line, marker in models:
        config, steps, train, valid = read_run(key)
        config.pop("model")
        if reference is not None and reference != config:
            raise ValueError("Configurations or data hashes differ")
        reference = config
        for ax, series in zip(axes, (train, valid)):
            ax.plot(steps, series, label=label, color=color, linestyle=line, linewidth=1.25,
                    marker=marker, markersize=3, markevery=[0, 1, 4, 9, 19, 29, 49])
    for ax, title, limits, ticks in zip(
        axes, ["Training", "Validation"], [(1.5, 6.4), (1.5, 4.45)],
        [[2, 3, 4, 5, 6], [1.5, 2, 2.5, 3, 3.5, 4]],
    ):
        ax.set_title(title, fontsize=9, pad=4)
        ax.set_xscale("log")
        ax.set_xlim(90, 5600)
        ax.set_xticks([100, 200, 500, 1000, 2000, 5000],
                      labels=["100", "200", "500", "1k", "2k", "5k"])
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.minorticks_off()
        ax.tick_params(length=2.5, width=.6, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9DFE5", linewidth=.5)
    axes[0].set_ylabel("Cross-entropy (nats/token)")
    fig.supxlabel("Optimizer update (log scale)", fontsize=8, y=.02)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.savefig(HERE / "fig_pretraining.pdf")
    fig.savefig(HERE / "fig_pretraining.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
