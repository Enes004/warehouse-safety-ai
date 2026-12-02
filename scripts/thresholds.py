"""Select a person operating threshold on validation and confirm it on test."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from scripts.audit import EXTENSIONS, dataset_sha256
from scripts.evaluate import errors_for_image, plt


BASELINE = 0.25
GRID = tuple(i / 100 for i in range(5, 91))
CRITERION = "Maximize validation person F2; ties: higher recall, then higher threshold."
MATCHING = "Class-aware descending confidence, one-to-one, IoU >= 0.50; confidence > threshold."


def collect(model, images, options, minimum):
    person = next(index for index, name in model.names.items() if name.casefold() == "person")
    samples = []
    for path in sorted(images.iterdir()):
        if path.suffix.lower() not in EXTENSIONS:
            continue
        image = cv2.imread(str(path))
        height, width = image.shape[:2]
        labels = []
        for line in (images.parent / "labels" / f"{path.stem}.txt").read_text().splitlines():
            if line.strip():
                cls, x, y, w, h = map(float, line.split())
                if int(cls) == person:
                    labels.append((person, np.array([(x-w/2)*width, (y-h/2)*height,
                                                     (x+w/2)*width, (y+h/2)*height])))
        boxes = model.predict(image, conf=minimum, rect=False, nms=False,
                              verbose=False, **options)[0].boxes.cpu().numpy()
        keep = boxes.cls == person
        samples.append((path.name, labels, boxes.xyxy[keep], boxes.conf[keep], boxes.cls[keep]))
    if not samples:
        raise ValueError(f"Empty split: {images}")
    return samples


def score(samples, threshold):
    tp = fp = fn = 0
    for _, labels, xyxy, conf, cls in samples:
        keep = conf > threshold
        boxes = SimpleNamespace(xyxy=xyxy[keep], conf=conf[keep], cls=cls[keep])
        result = SimpleNamespace(boxes=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: boxes)))
        _, bad, missed = errors_for_image(result, labels)
        fp += len(bad)
        fn += len(missed)
        tp += len(labels) - len(missed)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return dict(threshold=threshold, tp=tp, fp=fp, fn=fn, precision=precision, recall=recall,
                f1=2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
                f2=5 * tp / (5 * tp + fp + 4 * fn) if tp + fp + fn else 0.0)


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def plot_thresholds(rows, chosen, out):
    figure, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), layout="constrained")
    x = [row["threshold"] for row in rows]
    for axis, fields in zip(axes, (("precision", "recall", "f1", "f2"), ("fp", "fn"))):
        for field in fields:
            axis.plot(x, [row[field] for row in rows], label=field.upper(), lw=1.8)
        axis.axvline(BASELINE, color="#64748b", linestyle=":", label="Orijinal")
        axis.axvline(chosen, color="#111827", linestyle="--", label="Seçilen")
        axis.set(xlabel="Person confidence eşiği", xlim=(.05, .90))
        axis.grid(alpha=.18)
        axis.legend(fontsize=8)
    axes[0].set(ylabel="Metrik", ylim=(0, 1.01))
    axes[1].set(ylabel="Kutu sayısı")
    figure.suptitle("Person çalışma noktası • Sadece validation ile seçim")
    figure.savefig(out / "validation_thresholds.png", dpi=260)
    figure.savefig(out / "validation_thresholds.pdf")
    plt.close(figure)


def tune(checkpoint, selection, out, compare_test):
    config = yaml.safe_load(Path(selection["data"]).read_text())
    root = Path(config["path"])
    if dataset_sha256(root, config) != selection["dataset_sha256"]:
        raise ValueError("Dataset digest changed")
    digest = sha256(checkpoint.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    model = YOLO(checkpoint)
    options = {"device": selection["device"], "imgsz": selection["imgsz"]}
    lock = out / "operating_point.json"
    if lock.is_file():
        frozen = json.loads(lock.read_text())
        if (frozen["checkpoint_sha256"] != digest or frozen["criterion"] != CRITERION
                or frozen["dataset_sha256"] != selection["dataset_sha256"]):
            raise ValueError("Existing operating point belongs to another protocol")
    else:
        samples = collect(model, root / config["val"], options, min(GRID))
        rows = [score(samples, threshold) for threshold in GRID]
        best = max(rows, key=lambda row: (row["f2"], row["recall"], row["threshold"]))
        baseline = next(row for row in rows if row["threshold"] == BASELINE)
        frozen = dict(criterion=CRITERION, matching=MATCHING, grid=list(GRID),
                      checkpoint_sha256=digest, dataset_sha256=selection["dataset_sha256"],
                      person_confidence=best["threshold"], forklift_confidence=BASELINE,
                      validation={"selected": best, "original": baseline},
                      validation_images=len(samples))
        with (out / "validation_thresholds.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(best))
            writer.writeheader()
            writer.writerows(rows)
        plot_thresholds(rows, best["threshold"], out)
        save_json(lock, frozen)
    if compare_test:
        threshold = frozen["person_confidence"]
        samples = collect(model, root / config["test"], options, min(BASELINE, threshold))
        save_json(out / "test_operating_point.json",
                  {"checkpoint_sha256": digest, "matching": MATCHING, "test_images": len(samples),
                   "selected": score(samples, threshold), "original": score(samples, BASELINE)})
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text())
    if selection["fixture_only"]:
        parser.error("Threshold analysis requires real data")
    torch.set_num_threads(selection["threads"])
    checkpoint = args.selection.parent / selection["checkpoint"]
    tune(checkpoint, selection, args.out, args.test)


if __name__ == "__main__":
    main()
