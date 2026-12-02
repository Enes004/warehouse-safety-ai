"""Download the pinned Hugging Face COCO archives and convert to audited YOLO layout."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

import cv2
import yaml

from scripts.audit import EXTENSIONS

REPOSITORY = "https://huggingface.co/datasets/keremberke/forklift-object-detection"
REVISION = "2c0f4e8e9085f3079b80137e780aab0e54936cfc"
NAMES = ["forklift", "person"]
EXPECTED = {
    "train": (295, "bf5c3364b39160d4d212a454b9a7689f8b89e81eab3ea3da50031c4e7bf92fe0"),
    "valid": (84, "0f8013a437dc85e8f218b252ce8cffa32b2724c8021cf6b983febd3a9145d53f"),
    "test": (42, "9baace711b989e84c731fa3b3e2b45f8a636880d475c2c2d6b91b8cdff803cbe"),
}


def convert_split(source, destination):
    with ZipFile(source) as archive:
        members = [path for path in archive.namelist() if not path.endswith("/")]
        if len(set(members)) != len(members):
            raise ValueError(f"{source.name}: duplicate archive member")
        annotations, = [path for path in members if PurePosixPath(path).name == "_annotations.coco.json"]
        data = json.loads(archive.read(annotations))
        parent = PurePosixPath(annotations).parent
        categories = {row["id"]: row["name"].strip().casefold() for row in data["categories"]}
        images = {row["id"]: row for row in data["images"]}
        if len(images) != len(data["images"]):
            raise ValueError(f"{source.name}: duplicate COCO image ID")

        boxes = defaultdict(list)
        counts = Counter({name: 0 for name in NAMES})
        for row in data["annotations"]:
            image = images[row["image_id"]]
            width, height = image["width"], image["height"]
            class_id = NAMES.index(categories[row["category_id"]])
            x, y, w, h = row["bbox"]
            if (not all(math.isfinite(value) for value in (x, y, w, h, width, height))
                    or width <= 0 or height <= 0 or w <= 0 or h <= 0
                    or x < 0 or y < 0 or x + w > width + 1e-4 or y + h > height + 1e-4):
                raise ValueError(f"{source.name}: invalid COCO box {row['id']} for {image['file_name']}")
            normalized = [(x + w / 2) / width, (y + h / 2) / height, w / width, h / height]
            counts[NAMES[class_id]] += 1
            boxes[row["image_id"]].append(f"{class_id} " + " ".join(f"{value:.10g}" for value in normalized))

        image_dir, label_dir = destination / "images", destination / "labels"
        image_dir.mkdir(parents=True)
        label_dir.mkdir()
        for image_id, row in images.items():
            name = PurePosixPath(row["file_name"])
            if len(name.parts) != 1 or name.suffix.lower() not in EXTENSIONS or "\\" in name.name:
                raise ValueError(f"{source.name}: unsupported image name {name}")
            image_file = image_dir / name.name
            label_file = label_dir / f"{name.stem}.txt"
            if label_file.exists():
                raise ValueError(f"{source.name}: duplicate label filename {label_file.name}")
            image_file.write_bytes(archive.read(str(parent / name)))
            image = cv2.imread(str(image_file))
            if image is None or image.shape[:2] != (row["height"], row["width"]):
                raise ValueError(f"{source.name}: image size or decode mismatch for {name}")
            label_file.write_text("".join(f"{box}\n" for box in boxes[image_id]))
    return {"images": len(images), "annotations": dict(counts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/forklift-hf"))
    parser.add_argument("--archives", type=Path, help="Use pre-existing train.zip, valid.zip and test.zip")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    try:
        with TemporaryDirectory(dir=out.parent, prefix=".forklift-import-") as temporary:
            temp = Path(temporary)
            converted = temp / "converted"
            for split, (expected, expected_digest) in EXPECTED.items():
                url = f"{REPOSITORY}/resolve/{REVISION}/data/{split}.zip"
                source = (args.archives or temp) / f"{split}.zip"
                if args.archives is None:
                    print(f"Downloading {url}", flush=True)
                    with urlopen(url, timeout=30) as response:
                        source.write_bytes(response.read())
                digest = hashlib.sha256(source.read_bytes()).hexdigest()
                if digest != expected_digest:
                    raise ValueError(f"{source.name}: SHA-256 differs from the published archive")
                stats = convert_split(source, converted / split)
                if stats["images"] != expected:
                    raise ValueError(f"{split}: expected {expected} images, found {stats['images']}")
                manifest[split] = {**stats, "sha256": digest,
                                   "url": url if args.archives is None else None}
            (converted / "data.yaml").write_text(yaml.safe_dump({"names": NAMES}, sort_keys=False))
            (converted / "source.json").write_text(json.dumps({
                "source": REPOSITORY, "reference_revision": REVISION, "license": "CC BY 4.0",
                "creator": "Mohamed Traore", "changes": "COCO boxes converted to YOLO; original splits retained",
                "archives": manifest,
            }, indent=2))
            converted.rename(out)
    except (URLError, OSError, BadZipFile, ValueError, KeyError) as error:
        parser.exit(1, f"Dataset import failed: {error}\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
