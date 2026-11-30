"""Reproduce Part 5 from the saved Part 4 validation predictions."""
import csv
import json
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HW2 = Path(__file__).resolve().parents[1]
RESULTS = HW2 / "results" / "Optimization"
FIGURE = HW2.parent / "report/hw2/figures/optimizer_ranks.pdf"
METHODS = ("sgd", "momentum", "adam")


def read_validation(name):
    with (RESULTS / f"{name}_validation.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    indexed = {row["chain_id"]: row for row in rows}
    if len(indexed) != len(rows) or not indexed:
        raise ValueError(f"Missing or duplicate validation chains in {name}")
    return indexed


def ranks(values):
    """Ascending ranks, averaging the occupied positions on exact ties."""
    return np.array([1 + (values < v).sum() + ((values == v).sum() - 1) / 2
                     for v in values])


def draw_figure(ids, delta, rank):
    order = np.argsort(delta.mean(axis=1), kind="stable")
    limit = np.abs(delta).max()
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 4.55), layout="constrained")
    for axis, indices in zip(axes, np.array_split(order, 2)):
        heatmap = axis.imshow(delta[indices], cmap="RdBu_r", vmin=-limit, vmax=limit,
                              aspect="auto", interpolation="nearest")
        axis.set_xticks(range(3), ["SGD", "Momentum", "Adam"], fontsize=8)
        axis.xaxis.tick_top()
        axis.set_yticks(range(len(indices)), [ids[i] for i in indices], fontsize=7)
        axis.tick_params(length=0)
        for row, i in enumerate(indices):
            for col in range(len(METHODS)):
                color = "white" if abs(delta[i, col]) > 0.6 * limit else "#1c2730"
                axis.text(col, row, f"{rank[i, col]:g}", color=color,
                          ha="center", va="center", fontsize=7)
        for spine in axis.spines.values():
            spine.set_visible(False)
    bar = fig.colorbar(heatmap, ax=axes, orientation="horizontal", shrink=0.65,
                       aspect=40, pad=0.02)
    bar.set_label("Change in NLL from the frozen CNN", fontsize=8)
    bar.ax.tick_params(labelsize=7)
    fig.savefig(FIGURE)
    plt.close(fig)


def main():
    baseline = read_validation("cnn_baseline")
    ids = sorted(baseline)
    base_nll = np.array([float(baseline[i]["nll"]) for i in ids])
    source = json.loads((HW2 / "results/CNN/plain.json").read_text())
    changes = []
    for name in METHODS:
        record = json.loads((RESULTS / f"{name}.json").read_text())
        prior = record["prior_source"]
        assert prior["cnn_checkpoint_sha256"] == source["checkpoint_sha256"]
        assert record["task"] == "gnn" and record["configuration"] == name
        assert record["updates"] == 200 and record["metadata"]["seed"] == 416
        assert record["selection_metric"] == "full_chain_macro_nll"
        candidates = [r for r in record["history"] if r["validation_nll"] is not None]
        assert [r["step"] for r in candidates] == [50, 100, 150, 200]
        assert record["selected_step"] == min(candidates, key=lambda r: r["validation_nll"])["step"]
        rows = read_validation(name)
        assert rows.keys() == baseline.keys()
        assert all(rows[i][k] == baseline[i][k] for i in ids
                   for k in ("length", "valid_pairs", "long_range_candidates"))
        nll = np.array([float(rows[i]["nll"]) for i in ids])
        np.testing.assert_allclose(nll.mean(), record["validation"]["nll"], atol=1e-7, rtol=0)
        changes.append(nll - base_nll)
    delta = np.column_stack(changes)
    assert np.isfinite(delta).all()
    rank = np.apply_along_axis(ranks, 0, delta)
    improved = (delta < 0).all(axis=1)
    for label, subset in (("all", delta), ("improved by all three", delta[improved])):
        scores = np.apply_along_axis(ranks, 0, subset)
        print(label, "chains:", len(scores))
        for a, b in combinations(range(3), 2):
            print(METHODS[a], METHODS[b], "Spearman:", np.corrcoef(scores[:, a], scores[:, b])[0, 1])
    print("Maximum rank spread:", np.ptp(rank, axis=1).max())
    print("Shared top ten:", (rank <= 10).all(axis=1).sum())
    print("Improved by each:", (delta < 0).sum(axis=0))
    print("Worse under all three:", (delta > 0).all(axis=1).sum())
    draw_figure(ids, delta, rank)
    with (RESULTS / "part5_chain_ranks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chain_id", "cnn_nll", *[f"{m}_delta_nll" for m in METHODS],
                         *[f"{m}_rank" for m in METHODS]])
        for i in np.argsort(delta.mean(axis=1), kind="stable"):
            writer.writerow([ids[i], base_nll[i], *delta[i], *rank[i]])


if __name__ == "__main__":
    main()
