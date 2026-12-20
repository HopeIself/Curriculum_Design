"""Rebuild Figures 5–13 and their source counts from independent offline runs."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ids.evaluation import score_predictions, input_hashes
from ids.preprocess import DATA_DIR, read_partition
from .benchmark import METHODS, run_trial


def plot_routing(raw, scenario, x, metric, ylabel, filename, out):
    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for method in METHODS:
        group = raw[(raw.scenario == scenario) & (raw.method == method)].groupby(x)
        if metric == "delivery":
            series = 100 * group.delivered.sum() / group.offered.sum()
        elif metric == "delay":
            series = 1000 * group.total_delay_s.sum() / group.delivered.sum().replace(0, np.nan)
        else:
            series = group[metric].mean()
        ax.plot(series.index, series.values, "o-", label=method)
    ax.set(xlabel="Nodes" if x == "nodes" else "Offered packets per second", ylabel=ylabel)
    ax.grid(alpha=.25)
    ax.legend()
    fig.savefig(out / filename, dpi=110)
    plt.close(fig)


def checked_scores(predictions, test_path):
    df = pd.read_csv(predictions)
    truth = read_partition(test_path)["label"].to_numpy()
    expected = ["truth", "KNN", "SVM", "ANN", "Ensemble"]
    if list(df.columns) != expected or not np.array_equal(df.truth, truth) or not df.isin([0, 1]).all().all():
        raise ValueError("Predictions must contain one binary decision per model and KDDTest+ row in original order.")
    return {name:score_predictions(truth, df[name]) for name in expected[1:]}


def run(data_dir, predictions, out):
    meta = json.loads(predictions.with_suffix(".metadata.json").read_text(encoding="utf8"))
    if (meta["predictions_sha256"] != hashlib.sha256(predictions.read_bytes()).hexdigest()
            or meta["input_sha256"] != input_hashes(data_dir)):
        raise ValueError("Training evidence belongs to different inputs or predictions.")
    scores = checked_scores(predictions, data_dir / "KDDTest+.txt")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in (42, 43, 44):
        for n in (100, 150, 200, 250, 300):
            rows.extend(dict(scenario="nodes", **r) for r in run_trial(n, 100, seed))
        for rate in (80, 90, 100, 110, 120):
            rows.extend(dict(scenario="rates", **r) for r in run_trial(200, rate, seed))
    raw = pd.DataFrame(rows)
    raw.to_csv(out / "routing_trials.csv", index=False)
    plots = (("delivery", "Packet delivery (%)", "pdr"), ("energy_mj", "Modeled transmit energy (mJ)", "energy"),
             ("delay", "Delay of delivered packets (ms)", "delay"),
             ("forward_count_variance", "Variance of forwarding counts", "stress"))
    for scenario,x,first,count in (("nodes","nodes",5,4), ("rates","rate",9,3)):
        for i,(metric,label,short) in enumerate(plots[:count], first):
            plot_routing(raw, scenario, x, metric, label, f"fig{i}_{short}_{scenario}.png", out)
    report = {"training":meta, "scores":scores,
              "routing":{"seeds":[42,43,44], "seconds":5,"rows":len(rows),"raw":"routing_trials.csv"}}
    (out / "experiment_results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    fig, ax = plt.subplots(figsize=(6.5,4), layout="constrained")
    ax.bar(scores.keys(), [100*s["accuracy"] for s in scores.values()])
    ax.set(ylabel="Official split accuracy (%)", ylim=(0,100))
    fig.savefig(out/"fig12_accuracy.png", dpi=110)
    plt.close(fig)
    s = scores["Ensemble"]
    matrix = np.array([[s["tn"],s["fp"]],[s["fn"],s["tp"]]])
    fig, ax = plt.subplots(figsize=(5.5,4), layout="constrained")
    ax.imshow(matrix,cmap="Blues")
    for (i,j),value in np.ndenumerate(matrix):
        ax.text(j,i,str(value),ha="center",va="center",color="white" if value>matrix.max()/2 else "black")
    ax.set(xticks=[0,1], yticks=[0,1], xticklabels=["Normal","Attack"], yticklabels=["Normal","Attack"],
           ylabel="Observed", xlabel="Predicted", title="Ensemble on KDDTest+")
    fig.savefig(out/"fig13_confusion_matrix.png", dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--predictions", type=Path, default=Path("results/predictions.csv.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/experiments"))
    args = parser.parse_args()
    run(args.data_dir, args.predictions, args.output_dir)
