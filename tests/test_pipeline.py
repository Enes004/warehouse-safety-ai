import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from scripts.analyze_three_seed import summarize
from scripts.audit import dataset_sha256
from scripts.evaluate import errors_for_image
from scripts.import_forklift import convert_split
from scripts.thresholds import score
from src.demo import annotate, in_zone, load_zone


class GeometryTests(unittest.TestCase):
    def test_bottom_center_and_boundary(self):
        zone = np.array([[10, 10], [50, 10], [50, 40], [10, 40]], np.float32)
        self.assertTrue(in_zone([10, 0, 20, 20], zone))
        self.assertTrue(in_zone([6, 0, 14, 40], zone))
        self.assertFalse(in_zone([12, 20, 24, 50], zone))

    def test_only_person_in_zone_warns(self):
        zone = np.array([[.1, .3], [.8, .3], [.8, .9], [.1, .9]], np.float32)
        frame = np.zeros((200, 480, 3), dtype=np.uint8)
        for class_id, expected in [(0, (40, 50, 245)), (1, (60, 220, 110))]:
            boxes = SimpleNamespace(xyxy=np.array([[80, 74, 130, 120]]),
                                    conf=np.array([.9]), cls=np.array([class_id]))
            result = SimpleNamespace(names={0: "person", 1: "forklift"},
                                     boxes=SimpleNamespace(cpu=lambda: boxes))
            rendered = annotate(frame.copy(), result, zone, .1)
            self.assertTrue(np.any(np.all(rendered[:40] == expected, axis=-1)))

    def test_top_detections_keep_both_confidence_labels_below_status_panel(self):
        zone = np.array([[.1, .3], [.8, .3], [.8, .9], [.1, .9]], np.float32)
        frame = np.zeros((300, 480, 3), dtype=np.uint8)
        boxes = SimpleNamespace(xyxy=np.array([[80, 0, 170, 150], [80, 8, 125, 160]]),
                                conf=np.array([.9, .8]), cls=np.array([0, 1]))
        result = SimpleNamespace(names={0: "forklift", 1: "person"},
                                 boxes=SimpleNamespace(cpu=lambda: boxes))
        with patch("src.demo.cv2.putText", wraps=cv2.putText) as draw_text:
            annotate(frame, result, zone, .1)
        labels = [(call.args[1], call.args[2][1]) for call in draw_text.call_args_list
                  if call.args[1].startswith(("forklift ", "person "))]
        self.assertEqual([label for label, _ in labels], ["forklift 0.90", "person 0.80"])
        self.assertGreater(labels[0][1], 45)
        self.assertGreater(labels[1][1], labels[0][1])

    def test_zone_validation(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "zone.json"
            path.write_text(json.dumps([[0, 0], [1, 1], [0, .75], [1, 0]]))
            with self.assertRaises(ValueError):
                load_zone(path)
            path.write_text(json.dumps([[0, 0], [1, 0], [1, 1]]))
            self.assertEqual(load_zone(path).shape, (3, 2))


class EvaluationTests(unittest.TestCase):
    def test_duplicate_and_wrong_class_count_as_errors(self):
        predictions = SimpleNamespace(
            xyxy=np.array([[0, 0, 10, 10], [0, 0, 10, 10], [10, 10, 20, 20]]),
            conf=np.array([.95, .8, .7]), cls=np.array([0, 0, 0]))
        result = SimpleNamespace(boxes=SimpleNamespace(cpu=lambda: SimpleNamespace(numpy=lambda: predictions)))
        labels = [(0, np.array([0, 0, 10, 10])), (1, np.array([10, 10, 20, 20]))]
        _, fp, fn = errors_for_image(result, labels)
        self.assertEqual((fp, fn), ([1, 2], [1]))


    def test_threshold_uses_strict_confidence_and_penalizes_false_negatives(self):
        samples = [("person.jpg", [(1, np.array([0, 0, 10, 10]))],
                    np.array([[0, 0, 10, 10], [15, 15, 20, 20]]),
                    np.array([.25, .5]), np.array([1, 1]))]
        baseline = score(samples, .25)
        lower = score(samples, .24)
        self.assertEqual((baseline["tp"], baseline["fp"], baseline["fn"]), (0, 1, 1))
        self.assertEqual((lower["tp"], lower["fp"], lower["fn"]), (1, 1, 0))
        self.assertAlmostEqual(lower["f2"], 5 / 6)

    def test_group_statistics_are_paired_and_use_sample_standard_deviation(self):
        results = {}
        for condition, values in (("A", (.1, .2, .3)), ("B", (.4, .3, .2))):
            for seed, value in enumerate(values):
                results[f"{condition}{seed}"] = {
                    **dict.fromkeys(("precision_macro", "recall_macro", "f1_macro",
                                     "map50", "map50_95"), value),
                    "per_class": {name: {"map50": value, "map50_95": value}
                                  for name in ("person", "forklift")},
                    "latency": {"mean_ms": 10, "fps": 100},
                }
        summary = summarize(results)
        self.assertAlmostEqual(summary["groups"]["A"]["map50"]["sample_sd"], .1)
        self.assertAlmostEqual(summary["groups"]["B_minus_A"]["map50"]["mean"], .1)
        self.assertAlmostEqual(summary["groups"]["B_minus_A"]["map50"]["sample_sd"], .2)
        self.assertAlmostEqual(summary["paired_differences"]["2"]["map50"], -.1)


class DatasetTests(unittest.TestCase):
    def test_import_maps_category_names_and_normalizes_coco_boxes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "split.zip"
            raw = np.zeros((100, 200, 3), dtype=np.uint8)
            encoded, image = cv2.imencode(".png", raw)
            self.assertTrue(encoded)
            annotations = {
                "categories": [{"id": 4, "name": "Person"}, {"id": 8, "name": "forklift"}],
                "images": [{"id": 3, "file_name": "item.png", "width": 200, "height": 100}],
                "annotations": [{"id": 1, "category_id": 4, "image_id": 3, "bbox": [20, 10, 60, 40]}],
            }
            with ZipFile(source, "w") as archive:
                archive.writestr("nested/_annotations.coco.json", json.dumps(annotations))
                archive.writestr("nested/item.png", image.tobytes())
            stats = convert_split(source, root / "train")
            self.assertEqual(stats, {"images": 1, "annotations": {"forklift": 0, "person": 1}})
            self.assertEqual((root / "train/labels/item.txt").read_text(), "1 0.25 0.3 0.3 0.4\n")

    def test_audit_and_cross_split_duplicate(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "data.yaml").write_text(yaml.safe_dump({"names": ["forklift", "person"]}))
            for index, split in enumerate(("train", "valid", "test")):
                (root / split / "images").mkdir(parents=True)
                (root / split / "labels").mkdir()
                pic = np.random.default_rng(index).integers(0, 255, (48, 48, 3), dtype=np.uint8)
                self.assertTrue(cv2.imwrite(str(root / split / "images" / "item.png"), pic))
                (root / split / "labels" / "item.txt").write_text("0 .3 .3 .2 .2\n1 .7 .7 .2 .2\n")
            out = root / "audit"
            command = [sys.executable, "-m", "scripts.audit", str(root), "--out", str(out), "--reviewed"]
            subprocess.run(command, check=True, capture_output=True)
            config = yaml.safe_load((out / "dataset.yaml").read_text())
            report = json.loads((out / "audit.json").read_text())
            self.assertEqual(report["splits"]["test"]["annotations"], {"forklift": 1, "person": 1})
            self.assertEqual(dataset_sha256(root, config), report["sha256"])
            source = root / "train/images/item.png"
            target = root / "test/images/item.png"
            target.write_bytes(source.read_bytes())
            self.assertNotEqual(dataset_sha256(root, config), report["sha256"])
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)
            self.assertFalse((out / "dataset.yaml").exists())
            report = json.loads((out / "audit.json").read_text())
            self.assertIn("Pixel duplicate crosses splits", report["errors"][0])


if __name__ == "__main__":
    unittest.main()
