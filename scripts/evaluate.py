"""Evaluate both frozen checkpoints and save metrics, timing, and error examples."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import cv2
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.utils.metrics import ConfusionMatrix
import yaml

from scripts.audit import dataset_sha256, EXTENSIONS


def iou(box, target):
    low = np.maximum(box[:2], target[:2])
    high = np.minimum(box[2:], target[2:])
    intersection = np.prod(np.maximum(high - low, 0))
    union = np.prod(box[2:] - box[:2]) + np.prod(target[2:] - target[:2]) - intersection
    return intersection / union if union > 0 else 0


def errors_for_image(result, labels):
    """Greedily match score-ordered predictions within class at IoU >= 0.50."""
    unmatched = set(range(len(labels)))
    false_positives = []
    predictions = result.boxes.cpu().numpy()
    for index in np.argsort(-predictions.conf, kind="stable"):
        box, cls = predictions.xyxy[index], int(predictions.cls[index])
        candidates = [(iou(box, labels[item][1]), item) for item in sorted(unmatched)
                      if labels[item][0] == cls]
        overlap, match = max(candidates, default=(0, -1))
        if overlap >= .50:
            unmatched.remove(match)
        else:
            false_positives.append(int(index))
    return predictions, false_positives, sorted(unmatched)


def plot_losses(csv_path, output):
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))
    keys = [key for key in rows[0] if key.startswith("train/") and key.endswith("_loss")]
    figure, axes = plt.subplots(1, len(keys), figsize=(3.4 * len(keys), 3), squeeze=False)
    for axis, key in zip(axes[0], keys):
        component = key.split("/")[1]
        for split in ("train", "val"):
            axis.plot([int(row["epoch"]) for row in rows],
                      [float(row[f"{split}/{component}"]) for row in rows], marker=".", label=split)
        axis.set(xlabel="Epoch", ylabel="Weighted loss", title=component)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output, dpi=240)
    plt.close(figure)


def examples(model, images, out, options):
    samples = sorted(p for p in images.iterdir()
                     if p.suffix.lower() in EXTENSIONS)
    if not samples:
        raise ValueError("No test images")
    directory = out / "examples"
    directory.mkdir(exist_ok=True)
    prediction_options = dict(options, conf=.25, verbose=False, rect=False, nms=False)
    warmup = cv2.imread(str(samples[0]))
    for _ in range(5):
        model.predict(warmup, **prediction_options)

    times, errors = [], []
    confusion = ConfusionMatrix(names=model.names)
    saved = {"fp": 0, "fn": 0, "tp": 0}
    for index, path in enumerate(samples):
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        start = time.perf_counter()
        result = model.predict(image, **prediction_options)[0]
        times.append(time.perf_counter() - start)
        labels = []
        for line in (images.parent / "labels" / (path.stem + ".txt")).read_text().splitlines():
            if line.strip():
                cls, x, y, w, h = map(float, line.split())
                labels.append((int(cls), np.array([(x-w/2)*width, (y-h/2)*height,
                                                   (x+w/2)*width, (y+h/2)*height])))
        predictions, fp, fn = errors_for_image(result, labels)
        confusion.process_batch(
            {"cls": torch.from_numpy(predictions.cls), "conf": torch.from_numpy(predictions.conf),
             "bboxes": torch.from_numpy(predictions.xyxy)},
            {"cls": torch.tensor([item[0] for item in labels]),
             "bboxes": torch.tensor(np.asarray([item[1] for item in labels], dtype=np.float32).reshape(-1, 4))},
            conf=.25, iou_thres=.50,
        )
        errors.append({"image": path.name, "fp": len(fp), "fn": len(fn)})
        if labels and not fp and not fn and saved["tp"] < 4:
            cv2.imwrite(str(directory / f"tp_{index:03}.jpg"), result.plot())
            saved["tp"] += 1
        if index < 3:
            cv2.imwrite(str(directory / f"prediction_{index:03}.jpg"), result.plot())
        for kind, misses in (("fp", fp), ("fn", fn)):
            if not misses or saved[kind] >= 4:
                continue
            rendered = result.plot()
            for item in misses:
                cls, box = labels[item] if kind == "fn" else (
                    int(predictions.cls[item]), predictions.xyxy[item])
                x1, y1, x2, y2 = map(int, box)
                color = (230, 40, 230) if kind == "fn" else (30, 30, 240)
                cv2.rectangle(rendered, (x1, y1), (x2, y2), color, 2)
                cv2.putText(rendered, f"{kind.upper()} {model.names[cls]}", (x1, max(16, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, .5, color, 2)
            cv2.imwrite(str(directory / f"{kind}_{index:03}.jpg"), rendered)
            saved[kind] += 1
    names = list(model.names.values()) + ["background"]
    matrix = confusion.matrix.astype(int)
    figure, axis = plt.subplots(figsize=(5.2, 4.4))
    axis.imshow(matrix, cmap="Blues")
    axis.set(xticks=range(len(names)), xticklabels=names, yticks=range(len(names)),
             yticklabels=names, xlabel="Ground truth", ylabel="Prediction")
    for row, column in np.ndindex(matrix.shape):
        axis.text(column, row, str(matrix[row, column]), ha="center", va="center",
                  color="white" if matrix[row, column] > matrix.max() / 2 else "black")
    figure.tight_layout()
    figure.savefig(out / "confusion_matrix.png", dpi=240)
    plt.close(figure)
    (out / "confusion_matrix.json").write_text(json.dumps({"labels": names, "matrix": matrix.tolist()}, indent=2))
    (out / "errors.json").write_text(json.dumps(errors, indent=2))
    return {"frames": len(times), "confidence": .25, "warmup_frames": 5,
            "mean_ms": float(np.mean(times) * 1000), "p95_ms": float(np.percentile(times, 95) * 1000),
            "fps": len(times) / sum(times)}


def evaluate(out, label, checkpoint, selection, *, save_pr=False):
    model = YOLO(checkpoint)
    data = selection["data"]
    options = {"device": selection["device"], "imgsz": selection["imgsz"]}
    metrics = model.val(data=data, split="test", batch=selection["batch"], workers=0,
                        conf=.001, rect=False, plots=False, nms=False, project=str(out), name=label,
                        **options)
    box = metrics.box
    per_class = {}
    for index, class_id in enumerate(box.ap_class_index):
        p, r, ap50, ap = box.class_result(index)
        per_class[model.names[int(class_id)]] = dict(precision=float(p), recall=float(r),
                                                     f1=float(box.f1[index]), map50=float(ap50),
                                                     map50_95=float(ap))
    config = yaml.safe_load(Path(data).read_text())
    (out / label).mkdir(exist_ok=True)
    plot_losses(checkpoint.parent.parent / "results.csv", out / label / "loss_curves.png")
    if save_pr:
        figure, axis = plt.subplots(figsize=(6, 4), layout="constrained")
        for index, class_id in enumerate(box.ap_class_index):
            axis.plot(box.px, box.prec_values[index],
                      label=f"{model.names[int(class_id)]} (AP50={box.ap50[index]:.3f})")
        axis.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
                 title=f"{label} • Test precision–recall (IoU 0.50)")
        axis.grid(alpha=.2)
        axis.legend(loc="lower left")
        figure.savefig(out / label / "precision_recall.png", dpi=260)
        figure.savefig(out / label / "precision_recall.pdf")
        plt.close(figure)
    speed = examples(model, Path(config["path"]) / config["test"], out / label, options)
    return {
        "precision_macro": float(box.mp), "recall_macro": float(box.mr),
        "f1_macro": float(np.mean(box.f1)),
        "map50": float(box.map50), "map50_95": float(box.map), "per_class": per_class,
        "latency": speed, "validator_ms_per_image": metrics.speed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--allow-fixture", action="store_true")
    args = parser.parse_args()
    run = args.run.resolve()
    selection = json.loads((run / "selection.json").read_text())
    if selection["fixture_only"] and not args.allow_fixture:
        parser.error("Synthetic fixture evaluation requires --allow-fixture")
    config = yaml.safe_load(Path(selection["data"]).read_text())
    if (config["names"] != selection["class_names"]
            or dataset_sha256(Path(config["path"]), config) != selection["dataset_sha256"]):
        parser.error("Dataset or class order changed after training")
    torch.set_num_threads(selection["threads"])
    training = json.loads((run / "training.json").read_text())
    checkpoints = {label: run / training[label]["checkpoint"] for label in ("A", "B")}
    for label, path in checkpoints.items():
        if hashlib.sha256(path.read_bytes()).hexdigest() != training[label]["checkpoint_sha256"]:
            parser.error(f"Checkpoint {label} changed after validation selection")
    out = run / "test"
    out.mkdir()
    results = {"fixture_only": selection["fixture_only"], "selected_by_validation": selection["experiment"]}
    for label in ("A", "B"):
        results[label] = evaluate(out, label, checkpoints[label], selection)
        (out / "metrics.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
