"""Rebuild the per-update objective and per-rollout reward for GRPO run01."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[2] / "hw3/code/outputs/part_three/run01"


def main():
    rows = json.loads((RUN / "grpo.json").read_text())["history"]
    if [r["step"] for r in rows] != list(range(1, 101)):
        raise ValueError("Expected optimizer steps 1 through 100.")
    # Both updates reuse the samples and their reward. Plot each rollout once.
    for i, (a, b) in enumerate(zip(rows[::2], rows[1::2]), 1):
        if a["rollout"] != i or b["rollout"] != i or a["rollout_reward"] != b["rollout_reward"]:
            raise ValueError(f"Inconsistent records for rollout {i}")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "font.size": 8, "pdf.fonttype": 42, "axes.linewidth": .6})
    fig, (obj, reward) = plt.subplots(1, 2, figsize=(5.5, 2.28),
                                      gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=.088, right=.98, bottom=.21, top=.84, wspace=.25)
    obj.set_title("GRPO training objective", fontsize=9, pad=5)
    obj.axhline(0, lw=.55, color="#748291")
    obj.plot([r["step"] for r in rows], [r["loss"] for r in rows],
             color="#8499AA", lw=.7)
    for j, label, col, marker in [(0, "First update", "#2365A1", "o"),
                                  (1, "Second update", "#BA5116", "s")]:
        group = rows[j::2]
        obj.plot([r["step"] for r in group], [r["loss"] for r in group],
                 ls="none", marker=marker, color=col, ms=2.4, mew=0, label=label)
    obj.legend(loc="upper left", frameon=True, edgecolor="none", framealpha=1,
               handlelength=.7, handletextpad=.35,
               borderaxespad=.18, markerscale=1.4, fontsize=7.5)
    obj.set_xlabel("Optimizer step", labelpad=3)
    obj.set_xticks([1, 20, 40, 60, 80, 100])
    obj.set_xlim(-1, 102)
    obj.set_yticks([-.06, -.03, 0, .03, .06, .09])
    obj.set_ylim(-.062, .09)
    obj.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))

    reward.set_title("Mean sentiment reward", fontsize=9, pad=5)
    reward.plot([r["rollout"] for r in rows[::2]], [r["rollout_reward"] for r in rows[::2]],
                color="#2365A1", lw=1.15, marker="o", ms=2.0, mew=0)
    reward.set_xticks([1, 10, 20, 30, 40, 50])
    reward.set_xlim(0, 51)
    reward.set_yticks([.4, .5, .6, .7, .8, .9, 1.0])
    reward.set_ylim(.36, 1.03)
    reward.set_xlabel("Rollout", labelpad=3)
    for ax in (obj, reward):
        ax.tick_params(length=2.5, width=.6, pad=2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#D9DFE5", linewidth=.5)
    fig.savefig(HERE / "fig_grpo.pdf")
    fig.savefig(HERE / "fig_grpo.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
