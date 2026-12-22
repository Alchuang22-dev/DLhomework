"""Independent Part Two loss figures and final-metric tables."""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"transformer": "Transformer", "linear": "Recurrent linear attention"}
COLORS = {"transformer": "#2766a8", "linear": "#d77932"}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _loss_figure(out, name, split, steps, values):
    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    ax.plot(steps, values, color=COLORS[name], linewidth=1.3,
            marker="o" if len(steps) <= 20 else None, markersize=3)
    ax.set(xlabel="Optimizer step", ylabel="Cross-entropy",
           title=f"{LABELS[name]} {split} loss")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.grid(alpha=0.2)
    figures = out / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(figures / f"{name}_{split}_loss.{suffix}", dpi=160)
    plt.close(fig)


def show_settings(config):
    """Display the selected configuration's main training settings."""
    from IPython.display import Markdown, display

    training, architecture = config["training"], config["model"]
    rate, optimizer = training["learning_rate"], training["optimizer"]
    rows = [
        ("Layers / width / heads", f"{architecture['n_layers']} / {architecture['dim']} / {architecture['n_heads']}"),
        ("Parameters per model", config["expected_parameters_per_model"]),
        ("Sequence length (tokens)", training["sequence_length"]),
        ("Optimizer updates per model", training["steps"]),
        ("Effective batch (sequences/update)", training["batch_size"]),
        ("Microbatch (sequences/pass)", training.get("microbatch_size", training["batch_size"])),
        ("Peak / final learning rate", f"{rate['peak']} / {rate['final']}"),
        ("Warmup updates", rate["warmup_steps"]),
        ("LR decay", rate["decay"]),
        ("Weight decay (matrices / other)", f"{optimizer['weight_decay_matrices']} / {optimizer['weight_decay_other']}"),
        ("Gradient-norm limit", optimizer["gradient_clip_norm"]),
        ("Validation interval (updates)", config["evaluation"]["every_steps"]),
        ("Validation windows", config["evaluation"]["windows"]),
    ]
    display(Markdown("| Setting | Value |\n| --- | --- |\n" +
                     "\n".join(f"| {key} | `{value}` |" for key, value in rows)))


def summarize(run_dir, out=None, *, models=None):
    """Export curves and a comparison table from completed pretraining runs.
    
    Parameters
    ----------
    run_dir : str or pathlib.Path
        Run directory containing transformer/ and/or linear/ results.
    out : str or pathlib.Path or None, optional
        Export directory. None writes into run_dir; existing exports are
        replaced without retraining the models.
    models : sequence of str or None, optional
        Restrict exports to transformer and/or linear. None includes both
        when their completed results are available.
    
    Returns
    -------
    output_dir : pathlib.Path
        Directory containing metrics.csv, independent train/validation PNG
        and PDF figures under figures/, and available Transformer generations.
    """
    from types import SimpleNamespace
    args = SimpleNamespace(run_dir=Path(run_dir), out=Path(out) if out else None)
    out = args.out or args.run_dir
    selected = list(LABELS) if models is None else list(models)
    if not selected or any(name not in LABELS for name in selected):
        raise ValueError("Choose transformer and/or linear.")
    try:
        runs = []
        for name in LABELS:
            if name not in selected:
                continue
            directory = args.run_dir / name
            if not (directory / "metrics.json").is_file() or not (directory / "final.pt").is_file():
                continue
            config = read_json(directory / "config.json")
            validation = read_json(directory / "validation.json")
            if validation[-1]["step"] != config["settings"]["training"]["steps"]:
                raise ValueError(f"{name} has not completed its configured training steps.")
            runs.append((name, directory, config, validation))
        if not runs:
            raise ValueError("No completed runs found; run the training cells first.")
        if len(runs) == 2:
            first, second = runs[0][2], runs[1][2]
            for key in ("settings", "data_sha256"):
                if first[key] != second[key]:
                    raise ValueError(f"The two runs have different {key}; compare runs with the same setup.")
        out.mkdir(parents=True, exist_ok=True)
        table, texts = [], []
        for name, directory, config, validation in runs:
            training = [json.loads(line) for line in
                        (directory / "training.jsonl").read_text().splitlines() if line.strip()]
            _loss_figure(out, name, "train", [row["step"] for row in training],
                         [row["loss"] for row in training])
            _loss_figure(out, name, "validation", [row["step"] for row in validation],
                         [row["ce"] for row in validation])
            stages = [("initial", validation[0])] if name == "transformer" else []
            stages.append(("final", validation[-1]))
            for stage, row in stages:
                table.append({"model": LABELS[name], "stage": stage, "step": row["step"],
                              "cross_entropy": row["ce"], "perplexity": row["perplexity"]})
            if name == "transformer":
                for stage in ("before", "after"):
                    path = directory / f"generation_{stage}.json"
                    if path.is_file():
                        texts.append(f"Transformer — {stage} training\n\n{read_json(path)['text']}\n")
        with (out / "metrics.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=["model", "stage", "step", "cross_entropy", "perplexity"])
            writer.writeheader()
            writer.writerows(table)
        if texts:
            (out / "generations.txt").write_text("\n".join(texts), encoding="utf-8")
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(str(error))
    return out
