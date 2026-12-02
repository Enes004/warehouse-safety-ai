"""Audit the exported YOLO dataset and write a reviewed training manifest."""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

SPLITS = {"train": "train", "val": "valid", "test": "test"}
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def dataset_sha256(root, split_paths):
    """Hash image/label bytes and paths; ignore trainer caches and audit files."""
    manifest = hashlib.sha256()
    for split in SPLITS:
        image_dir = root / split_paths[split]
        paths = [p for p in image_dir.glob("*") if p.suffix.lower() in EXTENSIONS]
        paths.extend((image_dir.parent / "labels").glob("*.txt"))
        for path in sorted(paths):
            manifest.update(str(path.relative_to(root)).encode() + b"\0")
            manifest.update(hashlib.sha256(path.read_bytes()).digest())
    return manifest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/audit"))
    parser.add_argument("--reviewed", action="store_true",
                        help="Record that a human reviewed annotation samples and split similarity candidates")
    args = parser.parse_args()
    root = args.dataset.resolve()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    approved = out / "dataset.yaml"
    approved.unlink(missing_ok=True)
    if not (root / "data.yaml").is_file():
        parser.error(f"Missing {root / 'data.yaml'}")
    names = yaml.safe_load((root / "data.yaml").read_text())["names"]
    if isinstance(names, dict):
        names = [names[index] for index in range(len(names))]
    if sorted(name.casefold() for name in names) != ["forklift", "person"]:
        parser.error(f"Expected exactly Person and Forklift, got {names}")

    errors, candidates, rows, stats = [], [], [], {}
    hashes = defaultdict(list)
    for split, folder in SPLITS.items():
        image_dir, label_dir = root / folder / "images", root / folder / "labels"
        images = sorted(p for p in image_dir.glob("*") if p.suffix.lower() in EXTENSIONS)
        labels = set(label_dir.glob("*.txt"))
        expected = [label_dir / (p.stem + ".txt") for p in images]
        if len(set(expected)) != len(images):
            errors.append(f"{folder}: nonunique image stems")
        errors.extend(f"Orphan label: {p.relative_to(root)}" for p in sorted(labels - set(expected)))
        counts = Counter({name: 0 for name in names})
        empty = 0
        sample_indices = set(np.linspace(0, len(images) - 1, min(12, len(images)), dtype=int))
        for index, (path, label) in enumerate(zip(images, expected)):
            key = str(path.relative_to(root))
            image = cv2.imread(str(path))
            if image is None:
                errors.append(f"Unreadable image: {key}")
                continue
            height, width = image.shape[:2]
            digest = hashlib.sha256(f"{height}x{width}:".encode() + image.tobytes()).hexdigest()
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
            low = cv2.dct(small.astype(np.float32))[:8, :8].ravel()[1:]
            fingerprint = int("".join("1" if bit else "0" for bit in low > np.median(low)), 2)
            hashes[digest].append((split, key))
            rows.append((split, key, fingerprint))
            if not label.is_file():
                errors.append(f"Missing label: {key}; use an empty file for a confirmed negative")
                continue
            try:
                lines = label.read_text().splitlines()
            except UnicodeError:
                errors.append(f"Unreadable label: {key}")
                continue
            seen = set()
            for number, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    cls, x, y, w, h = map(float, line.split())
                    if (not np.isfinite([cls, x, y, w, h]).all() or cls % 1
                            or not 0 <= cls < len(names) or not 0 < w <= 1 or not 0 < h <= 1
                            or not -1e-4 <= x - w/2 <= x + w/2 <= 1.0001
                            or not -1e-4 <= y - h/2 <= y + h/2 <= 1.0001):
                        raise ValueError
                    record = (cls, x, y, w, h)
                    if record in seen:
                        raise ValueError
                    seen.add(record)
                except ValueError:
                    errors.append(f"Invalid or repeated box: {key}:{number}")
                    continue
                counts[names[int(cls)]] += 1
                if split != "test":
                    cv2.rectangle(image, (round((x-w/2)*width), round((y-h/2)*height)),
                                  (round((x+w/2)*width), round((y+h/2)*height)), (30, 220, 90), 2)
                    cv2.putText(image, names[int(cls)], (round((x-w/2)*width), max(14, round((y-h/2)*height))),
                                cv2.FONT_HERSHEY_SIMPLEX, .5, (30, 220, 90), 1)
            empty += not seen
            if split != "test" and index in sample_indices:
                cv2.imwrite(str(out / f"{split}_{index:03}.jpg"), image)
        if not images or any(count == 0 for count in counts.values()):
            errors.append(f"{folder}: missing images or class coverage")
        stats[split] = {"images": len(images), "label_files": len(labels),
                        "annotations": dict(counts), "empty_labels": empty}

    duplicates = [group for group in hashes.values() if len(group) > 1]
    for group in duplicates:
        if len({split for split, _ in group}) > 1:
            errors.append(f"Pixel duplicate crosses splits: {group}")
    for (a_split, a, a_hash), (b_split, b, b_hash) in combinations(rows, 2):
        if a_split != b_split and (a_hash ^ b_hash).bit_count() <= 8:
            candidates.append({"distance": (a_hash ^ b_hash).bit_count(), "images": [a, b]})
    candidates.sort(key=lambda item: item["distance"])
    config = {"path": str(root), "names": names}
    config.update({split: f"{folder}/images" for split, folder in SPLITS.items()})
    report = {"splits": stats, "sha256": dataset_sha256(root, config), "errors": errors,
              "pixel_duplicates": duplicates, "cross_split_phash_candidates": candidates,
              "reviewed": args.reviewed}
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    for index, candidate in enumerate(candidates[:50]):
        panels = [cv2.resize(cv2.imread(str(root / path)), (320, 320)) for path in candidate["images"]]
        cv2.imwrite(str(out / f"similar_{index:03}.jpg"), cv2.hconcat(panels))
    print(json.dumps({"splits": stats, "errors": len(errors), "candidate_pairs": len(candidates)}, indent=2))
    if errors:
        raise SystemExit("Resolve errors in audit.json before training.")
    if args.reviewed:
        approved.write_text(yaml.safe_dump(config, sort_keys=False))


if __name__ == "__main__":
    main()
