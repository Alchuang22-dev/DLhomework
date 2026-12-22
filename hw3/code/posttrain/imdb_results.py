"""Independent Part Three figures and saved-text displays; no model loading."""

import json
import math
from pathlib import Path

from .imdb_settings import FIELDS


METRICS = {
    ("sft", "loss"): ("SFT training loss", "step", "Optimizer step", "Token cross-entropy"),
    ("sft", "val_loss"): ("SFT validation loss", "step", "Optimizer step", "Token cross-entropy"),
    ("sft", "lr"): ("SFT learning rate", "step", "Optimizer step", "Learning rate"),
    ("dpo", "loss"): ("DPO training loss", "step", "Optimizer step", "Preference loss"),
    ("dpo", "val_loss"): ("DPO validation loss", "step", "Optimizer step", "Preference loss"),
    ("dpo", "accuracy"): ("DPO training accuracy", "step", "Optimizer step", "Preference accuracy"),
    ("dpo", "val_accuracy"): ("DPO validation accuracy", "step", "Optimizer step", "Preference accuracy"),
    ("grpo", "loss"): ("GRPO training objective", "step", "Optimizer step", "Clipped objective + KL"),
    ("grpo", "rollout_reward"): ("GRPO rollout reward", "rollout", "Rollout", "Mean positive-class probability"),
}


def plot_metric(directory, stage, metric):
    """Save one raw metric per figure; collapse repeated rollout-reward entries."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    directory = Path(directory)
    title, x_key, x_label, y_label = METRICS[stage, metric]
    history = json.loads((directory / f"{stage}.json").read_text())["history"]
    points = {row[x_key]: row[metric] for row in history if metric in row}
    if not points:
        raise ValueError(f"No {metric} values in {stage}.json")
    ordered = sorted(points.items())
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(*zip(*ordered), linewidth=1.3, marker="o" if len(ordered) <= 20 else None,
            markersize=3)
    ax.set(title=title, xlabel=x_label, ylabel=y_label)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    if metric in ("accuracy", "val_accuracy", "rollout_reward"):
        ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path = directory / "figures" / f"{stage}_{metric}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def show_metric(directory, stage, metric):
    """Render a saved metric without rerunning training or generation."""
    from notebook_utils import show_image

    show_image(plot_metric(directory, stage, metric))


def show_reviews(directory, stage, count=2):
    """Display this stage's reward and samples without a cross-stage dashboard."""
    result = json.loads((Path(directory) / f"{stage}_generated.json").read_text())
    print(f"{stage.upper()} | mean sentiment reward: {result['mean_reward']:.4f} "
          f"| samples: {len(result['samples'])}")
    for index, sample in enumerate(result["samples"][:count], 1):
        print(f"\nSample {index} | reward {sample['reward']:.4f}\n"
              f"Prompt: {sample['prompt']}\nContinuation: {sample['text']}")


def show_config(config, section):
    """Show the actual selected normal/quick values and their units."""
    from IPython.display import Markdown, display

    rows = ["| Parameter | Value | Meaning |", "| --- | --- | --- |"]
    for key, (_, meaning) in FIELDS[section].items():
        value = json.dumps(config[section][key])
        rows.append(f"| `{key}` | `{value}` | {meaning} |")
    display(Markdown("\n".join(rows)))
    settings = config[section]
    if section == "sft":
        count = math.ceil(settings["batch_size"] / settings["microbatch_size"])
        print(f"One epoch over packed blocks; up to {count} gradient microbatches per update.")
    elif section == "dpo":
        count = min(settings["max_steps"], math.ceil(settings["pairs"] / settings["batch_size"]))
        print(f"At most {count} updates; actual count is computed after filtering tied pairs.")
    elif section == "grpo":
        count = settings["prompts_per_rollout"] * settings["group_size"]
        updates = settings["rollouts"] * settings["updates_per_rollout"]
        print(f"{count} completions sampled per rollout; {updates} optimizer updates in total.")
