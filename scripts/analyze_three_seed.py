"""Freeze the validation winner and operating point, then evaluate all six test runs."""
import argparse
import csv
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
import yaml

from scripts.audit import dataset_sha256
from scripts.evaluate import evaluate, plt
from scripts.thresholds import save_json, tune


METRICS = {
    "precision_macro": "Precision",
    "recall_macro": "Recall",
    "f1_macro": "Macro F1",
    "map50": "mAP50",
    "map50_95": "mAP50–95",
    "person_ap50": "Person AP50",
    "person_ap50_95": "Person AP50–95",
    "forklift_ap50": "Forklift AP50",
    "forklift_ap50_95": "Forklift AP50–95",
    "latency_ms": "Latency (ms)",
    "fps": "FPS",
}


def read(path):
    return json.loads(path.read_text())


def collect_runs(root, seed_count=3):
    runs = {}
    reference = None
    for seed in range(seed_count):
        directory = root / f"seed{seed}"
        protocol = read(directory / "protocol.json")
        common = protocol.pop("resolved_common")
        if common.pop("seed") != seed or common["epochs"] != 35 or protocol["fixture_only"]:
            raise ValueError(f"Invalid training protocol: {directory}")
        signature = (protocol, common)
        if reference is not None and signature != reference:
            raise ValueError(f"Different training conditions: {directory}")
        reference = signature
        selection = read(directory / "selection.json")
        if (selection["dataset_sha256"] != protocol["dataset_sha256"]
                or selection["device"] != protocol["device"]
                or selection["threads"] != protocol["threads"]
                or selection["imgsz"] != common["imgsz"]
                or selection["batch"] != common["batch"]
                or selection["fixture_only"]):
            raise ValueError(f"Dataset signature does not agree: {directory}")
        training = read(directory / "training.json")
        for condition in ("A", "B"):
            label = f"{condition}{seed}"
            record = training[label]
            checkpoint = directory / record["checkpoint"]
            if (record["epochs_run"] != 35
                    or sha256(checkpoint.read_bytes()).hexdigest() != record["checkpoint_sha256"]):
                raise ValueError(f"Invalid training record or checkpoint: {label}")
            args = yaml.safe_load((checkpoint.parent.parent / "args.yaml").read_text())
            expected = dict(common, seed=seed, **protocol["configuration"][condition])
            if any(args[key] != value for key, value in expected.items()) or args["augmentations"] != []:
                raise ValueError(f"Resolved training arguments differ: {label}")
            with (checkpoint.parent.parent / "results.csv").open() as stream:
                epochs = [int(row["epoch"]) for row in csv.DictReader(stream)]
            if epochs != list(range(1, 36)):
                raise ValueError(f"Expected 35 ordered epoch records: {label}")
            runs[label] = {**record, "checkpoint": str(checkpoint.relative_to(root)), "seed": seed}
    config = yaml.safe_load(Path(selection["data"]).read_text())
    if (config["names"] != selection["class_names"]
            or dataset_sha256(Path(config["path"]), config) != protocol["dataset_sha256"]):
        raise ValueError("Dataset changed after training")
    return selection, runs


def flatten(row):
    flat = {key: row[key] for key in tuple(METRICS)[:5]}
    for cls, values in row["per_class"].items():
        flat[f"{cls}_ap50"] = values["map50"]
        flat[f"{cls}_ap50_95"] = values["map50_95"]
    flat.update(latency_ms=row["latency"]["mean_ms"], fps=row["latency"]["fps"])
    return flat


def summarize(test, seeds=(0, 1, 2)):
    rows = {label: flatten(row) for label, row in test.items()}
    groups = {}
    for condition in ("A", "B"):
        groups[condition] = {}
        for metric in METRICS:
            series = [rows[f"{condition}{seed}"][metric] for seed in seeds]
            groups[condition][metric] = {"mean": mean(series), "sample_sd": stdev(series)}
    delta = {str(seed): {metric: rows[f"B{seed}"][metric] - rows[f"A{seed}"][metric]
                         for metric in METRICS} for seed in seeds}
    paired = {}
    for metric in METRICS:
        series = [delta[str(seed)][metric] for seed in seeds]
        paired[metric] = {"mean": mean(series), "sample_sd": stdev(series)}
    groups["B_minus_A"] = paired
    return {"individual": rows, "groups": groups, "paired_differences": delta}


def finish_plot(figure, out, name):
    figure.savefig(out / f"{name}.png", dpi=270)
    figure.savefig(out / f"{name}.pdf")
    plt.close(figure)


def plots(root, runs, analysis, out):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "axes.labelcolor": "#16263a"})
    colors = {"A": "#435e7b", "B": "#0f957c"}
    groups = analysis["groups"]
    seeds = [int(value) for value in analysis["paired_differences"]]
    for name, keys in (("comparison", tuple(METRICS)[:5]),
                       ("comparison_ap", tuple(METRICS)[5:9]),
                       ("comparison_speed", tuple(METRICS)[9:])):
        fig, axes = plt.subplots(1, len(keys), figsize=(2.05*len(keys), 3.25),
                                 layout="constrained", squeeze=False)
        for axis, key in zip(axes[0], keys):
            for x, condition in enumerate("AB"):
                stats = groups[condition][key]
                axis.bar(x, stats["mean"], yerr=stats["sample_sd"], width=.63,
                         color=colors[condition], capsize=4, alpha=.85)
                axis.scatter(x + np.linspace(-.11, .11, len(seeds)),
                             [analysis["individual"][f"{condition}{s}"][key] for s in seeds],
                             color="#18263b", zorder=3, s=14)
            axis.set(xticks=(0, 1), xticklabels=("OFF", "ON"), title=METRICS[key])
            if key not in {"latency_ms", "fps"}:
                axis.set_ylim(0, 1.05)
            axis.grid(axis="y", alpha=.18)
            axis.set_axisbelow(True)
        fig.suptitle(f"Test • Ortalama ± örneklem standart sapması (n={len(analysis['paired_differences'])})")
        finish_plot(fig, out, name)

    styles = ["-", "--", ":"]
    specs = [
        ("map_curves", [["metrics/mAP50(B)", "metrics/mAP50-95(B)"]]),
        ("all_loss_curves", [[f"{split}/{component}_loss" for component in ("box", "cls", "l1")]
                             for split in ("train", "val")]),
    ]
    for name, grid in specs:
        fig, axes = plt.subplots(len(grid), len(grid[0]), figsize=(3.65*len(grid[0]), 2.8*len(grid)),
                                 layout="constrained", squeeze=False)
        for label, run in runs.items():
            checkpoint = root / run["checkpoint"]
            with (checkpoint.parent.parent / "results.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            for row_axes, columns in zip(axes, grid):
                for axis, key in zip(row_axes, columns):
                    axis.plot([int(row["epoch"]) for row in rows], [float(row[key]) for row in rows],
                              color=colors[label[0]], linestyle=styles[run["seed"]], label=label, lw=1.35)
                    axis.set(xlabel="Epoch", title=key.split("/")[-1].replace("(B)", ""))
                    axis.grid(alpha=.17)
                    if name == "all_loss_curves":
                        axis.set_ylabel(key.split("/")[0])
        axes[0, 0].legend(ncols=2, fontsize=7)
        finish_plot(fig, out, name)


def run(root, *, seed_count=3, output=None):
    selection, runs = collect_runs(root, seed_count)
    destination = output or root
    destination.mkdir(parents=True, exist_ok=True)
    winner = min(runs, key=lambda label: (-runs[label]["validation_map50_95"], label))
    checkpoint = root / runs[winner]["checkpoint"]
    selection.update(experiment=winner, checkpoint=os.path.relpath(checkpoint, destination),
                     criterion=f"Highest validation mAP50–95 across {len(runs)} runs; lexical tie-break.",
                     selected_seed_count=seed_count, provisional=seed_count < 3,
                     validation_map50_95=runs[winner]["validation_map50_95"],
                     checkpoint_sha256=runs[winner]["checkpoint_sha256"])
    frozen = destination / "selection.json"
    if frozen.exists() and read(frozen) != selection:
        raise ValueError("Frozen model selection differs from current training records")
    save_json(frozen, selection)
    torch.set_num_threads(selection["threads"])
    tune(checkpoint, selection, destination / "thresholds", compare_test=True)
    out = destination / "test"
    out.mkdir(exist_ok=True)
    training = {label: {**row, "checkpoint": os.path.relpath(root / row["checkpoint"], destination)}
                for label, row in runs.items()}
    save_json(destination / "training.json", training)
    metrics = {}
    for label, record in runs.items():
        metric_file = out / label / "metrics.json"
        checkpoint = root / record["checkpoint"]
        if metric_file.exists():
            previous = read(metric_file)
            if (previous["checkpoint_sha256"] != record["checkpoint_sha256"]
                    or previous["dataset_sha256"] != selection["dataset_sha256"]):
                raise ValueError(f"Cached evaluation mismatch: {label}")
            metrics[label] = previous["metrics"]
        else:
            metrics[label] = evaluate(out, label, checkpoint, selection, save_pr=True)
            save_json(metric_file, dict(checkpoint_sha256=record["checkpoint_sha256"],
                                        dataset_sha256=selection["dataset_sha256"], metrics=metrics[label]))
    analysis = summarize(metrics, range(seed_count))
    save_json(out / "metrics.json", metrics)
    for filename, records, index in (("individual.csv", analysis["individual"], "run"),
                                      ("paired.csv", analysis["paired_differences"], "seed")):
        with (out / filename).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=[index, *METRICS])
            writer.writeheader()
            writer.writerows({index: label, **row} for label, row in records.items())
    plots(root, runs, analysis, out)
    save_json(out / "summary.json", analysis)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("results/three_seed"))
    parser.add_argument("--interim", action="store_true",
                        help="After a runtime block, compare only completed seed 0 and 1 pairs in an isolated folder")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.interim:
        run(root, seed_count=2, output=root / "interim")
    else:
        run(root)


if __name__ == "__main__":
    main()
