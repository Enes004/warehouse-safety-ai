"""Train the controlled pair, then select a checkpoint by validation mAP50-95."""
import argparse
import csv
import hashlib
import json
import platform
import shutil
from pathlib import Path
import time

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO
import yaml

from scripts.audit import dataset_sha256

PRETRAINED_SHA256 = "9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef"


def create_smoke_data(root):
    """Build an artificial plumbing fixture, isolated from all research data."""
    root = root.resolve()
    generator = np.random.default_rng(42)
    for split in ("train", "val", "test"):
        images, labels = root / split / "images", root / split / "labels"
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        for index in range(4):
            image = generator.integers(10, 55, (128, 128, 3), dtype=np.uint8)
            cv2.rectangle(image, (20, 28), (40, 88), (80, 150, 230), -1)
            cv2.rectangle(image, (63, 57), (113, 96), (200, 190, 45), -1)
            cv2.imwrite(str(images / f"{index}.png"), image)
            (labels / f"{index}.txt").write_text("0 .234375 .453125 .15625 .46875\n"
                                                "1 .6875 .59765625 .390625 .3046875\n")
    config = root / "fixture.yaml"
    config.write_text(yaml.safe_dump({"path": str(root), "train": "train/images",
                                     "val": "val/images", "test": "test/images",
                                     "names": ["person", "forklift"]}))
    return config



def write_record(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def epoch_rows(run_dir):
    log = run_dir / "results.csv"
    if not log.exists():
        return []
    with log.open() as stream:
        return list(csv.DictReader(stream))


def cumulative_seconds(rows):
    elapsed = [float(row["time"]) for row in rows]
    return sum(t - old if t >= old else t for old, t in zip([0.0] + elapsed, elapsed))


def recover_checkpoint(run_dir):
    last = run_dir / "weights/last.pt"
    best = run_dir / "weights/best.pt"
    if last.is_file() and best.is_file():
        try:
            return YOLO(last)
        except (OSError, RuntimeError, EOFError, ValueError) as error:
            print(f"Unusable checkpoint {last}: {error}", flush=True)
    if run_dir.exists():
        archived = run_dir.with_name(f"{run_dir.name}-interrupted-{time.time_ns()}")
        shutil.move(run_dir, archived)
        print(f"Preserved incomplete attempt at {archived}", flush=True)
    return None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("results/audit/dataset.yaml"))
    parser.add_argument("--weights", type=Path, default=Path("data/yolo26n.pt"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiments.yaml"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2))
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume-run", action="store_true", help="Continue an interrupted run from last.pt")
    args = parser.parse_args()
    out = (args.out or Path("results/smoke" if args.smoke else "results/experiment")).resolve()
    if args.threads < 1:
        parser.error("Use at least one PyTorch thread")
    if not args.weights.is_file() or args.weights.name != "yolo26n.pt":
        parser.error("--weights must identify the pretrained yolo26n.pt")
    if not args.smoke and not args.data.is_file():
        parser.error("Dataset manifest missing. Run the dataset audit first.")
    weights_sha256 = hashlib.sha256(args.weights.read_bytes()).hexdigest()
    if weights_sha256 != PRETRAINED_SHA256:
        parser.error("Checkpoint digest differs from the verified official COCO weights")
    if not args.smoke:
        audit = args.data.parent / "audit.json"
        if not audit.is_file():
            parser.error(f"Missing audit metadata {audit}")
        review = json.loads(audit.read_text())
        if not review["reviewed"] or review["errors"]:
            parser.error("Dataset audit requires completed review and zero blocking errors")
    if args.resume_run and (args.smoke or not (out / "protocol.json").is_file()):
        parser.error("--resume-run requires an existing real-data run")
    out.mkdir(parents=True, exist_ok=args.resume_run)
    data = create_smoke_data(out / "fixture") if args.smoke else args.data.resolve()
    data_config = yaml.safe_load(data.read_text())
    fingerprint = dataset_sha256(Path(data_config["path"]), data_config)
    if not args.smoke and fingerprint != review["sha256"]:
        parser.error("Dataset contents changed after the audit")
    torch.set_num_threads(args.threads)
    device = ("0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    config = yaml.safe_load(args.config.read_text())
    common = dict(config["common"])
    if args.seed is not None:
        common.update(seed=args.seed, patience=0)
    if args.smoke:
        common.update(epochs=1, imgsz=128, batch=4)
    cpu = platform.processor()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        cpu = next((line.split(":", 1)[1].strip() for line in cpuinfo.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    protocol = {
        "configuration": config, "resolved_common": common,
        "fixture_only": args.smoke, "device": device, "threads": args.threads,
        "cpu": cpu, "os": platform.platform(),
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(), "torch": torch.__version__,
        "ultralytics": ultralytics.__version__, "opencv": cv2.__version__,
        "weights_sha256": weights_sha256, "dataset_sha256": fingerprint,
        "numpy": np.__version__, "pyyaml": yaml.__version__,
        "audit_sha256": hashlib.sha256(audit.read_bytes()).hexdigest() if not args.smoke else None,
    }
    protocol_path = out / "protocol.json"
    training_path = out / "training.json"
    if args.resume_run:
        if json.loads(protocol_path.read_text()) != protocol:
            parser.error("The dataset, training settings or software changed since this run began")
    else:
        write_record(protocol_path, protocol)
    runs = json.loads(training_path.read_text()) if training_path.is_file() else {}
    for condition in ("A", "B"):
        label = condition if args.seed is None else f"{condition}{args.seed}"
        if label in runs:
            continue
        run_dir = out / label
        best = run_dir / "weights/best.pt"
        start = time.perf_counter()
        recovered = recover_checkpoint(run_dir) if args.resume_run else None
        rows = epoch_rows(run_dir)
        complete = (recovered is not None and int(recovered.ckpt["epoch"]) in (-1, common["epochs"] - 1)
                    and [int(r["epoch"]) for r in rows] == list(range(1, common["epochs"] + 1)))
        previous_seconds = 0.0
        resumed_from = None
        if complete:
            # An interruption after the last training epoch only needs validation and metadata.
            duration = cumulative_seconds(rows)
            epochs_run = common["epochs"]
            optimizer = common["optimizer"]
        else:
            if recovered is not None:
                model = recovered
                resumed_from = int(model.ckpt["epoch"]) + 1
                if not 0 < resumed_from < common["epochs"]:
                    raise ValueError(f"Checkpoint and epoch log disagree: {run_dir}")
                accepted = [row for row in rows if int(row["epoch"]) <= resumed_from]
                previous_seconds = cumulative_seconds(accepted)
                if len(accepted) != len(rows):
                    old = run_dir / f"results-interrupted-{time.time_ns()}.csv"
                    shutil.copy2(run_dir / "results.csv", old)
                    with (run_dir / "results.csv").open("w", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                        writer.writeheader()
                        writer.writerows(accepted)
                model.train(resume=True, device=device)
            else:
                model = YOLO(args.weights.resolve())
                if (model.model.yaml.get("scale") != "n" or len(model.names) != 80
                        or not model.model.yaml.get("end2end")):
                    raise ValueError("Expected the 80-class end-to-end YOLO26n pretrained checkpoint")
                model.train(data=str(data), device=device, project=str(out), name=label,
                            augmentations=[], **common, **config[condition])
            duration = previous_seconds + time.perf_counter() - start
            best = Path(model.trainer.best).resolve()
            epochs_run = model.trainer.epoch + 1
            optimizer = type(model.trainer.optimizer).__name__
        validation = YOLO(best).val(data=str(data), split="val", device=device, imgsz=common["imgsz"],
                                   batch=common["batch"], workers=0, rect=False, plots=False, nms=False,
                                   project=str(out), name=f"{label}_selection")
        runs[label] = {"seconds": duration, "checkpoint": str(best.relative_to(out)),
                       "checkpoint_sha256": hashlib.sha256(best.read_bytes()).hexdigest(),
                       "validation_map50_95": float(validation.box.map),
                       "optimizer": optimizer,
                       "epochs_run": epochs_run,
                       "resumed_from_epoch": resumed_from}
        write_record(training_path, runs)
    winner = max(runs, key=lambda label: runs[label]["validation_map50_95"])
    write_record(out / "selection.json", {
        "criterion": "Validation mAP50-95 of best.pt; ties select A",
        "experiment": winner, "checkpoint": runs[winner]["checkpoint"],
        "data": str(data), "imgsz": common["imgsz"], "batch": common["batch"],
        "device": device, "threads": args.threads, "fixture_only": args.smoke,
        "dataset_sha256": fingerprint, "class_names": data_config["names"],
    })


if __name__ == "__main__":
    main()
