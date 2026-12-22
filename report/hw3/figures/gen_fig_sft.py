"""Rebuild the SFT figure from the saved Part Three run01 history."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "hw3/code/outputs/part_three/run01"


def main():
    history = json.loads((RUN / "sft.json").read_text())["history"]
    train = [r for r in history if "loss" in r]
    val = [r for r in history if "val_loss" in r]
    steps = [r["step"] for r in train]
    if steps != list(range(1, 355)) or [r["step"] for r in val] != [0, 100, 200, 300, 354]:
        raise ValueError("Expected all 354 updates and five validation results from run01.")

    # Use actual target counts for the partially padded block and the last batch.
    window = 20
    smooth = []
    for end in range(window, len(train) + 1):
        rows = train[end - window:end]
        smooth.append(sum(r["loss"] * r["targets"] for r in rows) /
                      sum(r["targets"] for r in rows))

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, (tr, va, lr) = plt.subplots(1, 3, figsize=(5.5, 1.67),
                                    gridspec_kw={"width_ratios": [1.55, 1, .95]})
    fig.subplots_adjust(left=.071, right=.975, bottom=.25, top=.83, wspace=.32)
    tr.plot(steps, [r["loss"] for r in train], lw=.55, color="#9BBBD5")
    tr.plot(steps[window - 1:], smooth, lw=1.25, color="#174E82")
    va.plot([r["step"] for r in val], [r["val_loss"] for r in val],
            lw=1.15, color="#BA5116", marker="o", markersize=3.2)
    lr.plot(steps, [r["lr"] * 1e5 for r in train], color="#2365A1", lw=1.25)

    for ax, title, limits, ticks in (
        (tr, "Training loss", (3.36, 4.05), [3.4, 3.6, 3.8, 4.0]),
        (va, "Validation loss", (3.665, 3.79), [3.68, 3.71, 3.74, 3.77]),
        (lr, r"Learning rate ($\times 10^{-5}$)", (-.07, 2.07), [0, 1, 2]),
    ):
        ax.set_title(title, fontsize=8.5, pad=4)
        ax.set_xlim(-13, 367)
        ax.set_xticks([0, 100, 200, 300, 354] if ax is tr else [0, 100, 200, 354])
        ax.set_ylim(*limits)
        ax.set_yticks(ticks)
        ax.tick_params(length=2.5, width=.6, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9DFE5", linewidth=.5)
    fig.supxlabel("Optimizer update", fontsize=8, y=.015)
    fig.savefig(HERE / "fig_sft.pdf")
    fig.savefig(HERE / "fig_sft.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
