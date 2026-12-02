"""Draw warehouse detections and warn when a person's foot point enters a zone."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np


def load_zone(path):
    points = np.asarray(json.loads(Path(path).read_text()), dtype=np.float32)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) < 3
            or not np.isfinite(points).all() or (points < 0).any() or (points > 1).any()
            or len(np.unique(points, axis=0)) != len(points)
            or cv2.contourArea(points) == 0):
        raise ValueError("Use a simple polygon with at least three distinct normalized points.")
    for previous, current, following in zip(np.roll(points, 1, axis=0), points,
                                            np.roll(points, -1, axis=0)):
        incoming, outgoing = current - previous, following - current
        cross = incoming[0] * outgoing[1] - incoming[1] * outgoing[0]
        if cross == 0 and incoming @ outgoing < 0:
            raise ValueError("Adjacent polygon edges must not overlap.")
    edges = list(zip(points, np.roll(points, -1, axis=0)))
    for (i, (a, b)), (j, (c, d)) in combinations(enumerate(edges), 2):
        if j == i + 1 or (i == 0 and j == len(edges) - 1):
            continue
        if segments_intersect(a, b, c, d):
            raise ValueError("Polygon edges must not intersect.")
    return points


def segments_intersect(a, b, c, d):
    def orientation(start, end, point):
        u, v = end - start, point - start
        return float(u[0] * v[1] - u[1] * v[0])

    if (np.maximum(a, b) < np.minimum(c, d)).any() or (np.maximum(c, d) < np.minimum(a, b)).any():
        return False
    return orientation(a, b, c) * orientation(a, b, d) <= 0 and (
        orientation(c, d, a) * orientation(c, d, b) <= 0
    )


def in_zone(box, polygon):
    x1, _, x2, y2 = box
    return cv2.pointPolygonTest(polygon, (float((x1 + x2) / 2), float(y2)), False) >= 0


def annotate(frame, prediction, zone, elapsed, thresholds=None):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    caption = "RESEARCH PROTOTYPE  /  Missed detections can show false SAFE"
    base_width = cv2.getTextSize(caption, font, .62, 1)[0][0]
    scale = min(.62, max(.1, .62 * (width - 26) / base_width))
    line_height = cv2.getTextSize("Person", font, scale, 1)[0][1] + 8
    panel_height = 2 * line_height + 8
    footer_top = height - line_height - 5
    label_regions = []
    polygon = (zone * [width - 1, height - 1]).astype(np.float32)
    contour = np.rint(polygon).astype(np.int32)
    warning = False
    counts = {"person": 0, "forklift": 0}
    boxes = prediction.boxes.cpu()
    overlay = frame.copy()
    cv2.fillPoly(overlay, [contour], (0, 190, 245))
    cv2.addWeighted(overlay, 0.19, frame, 0.81, 0, frame)
    cv2.polylines(frame, [contour], True, (0, 190, 245), 2, cv2.LINE_AA)
    for box, score, cls in zip(boxes.xyxy.tolist(), boxes.conf.tolist(), boxes.cls.tolist()):
        name = prediction.names[int(cls)]
        category = name.casefold()
        if category not in counts or (thresholds is not None and score <= thresholds[category]):
            continue
        counts[category] += 1
        person = category == "person"
        inside = person and in_zone(box, polygon)
        warning |= inside
        color = (40, 50, 245) if inside else ((60, 220, 110) if person else (240, 165, 45))
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        if person:
            cv2.circle(frame, (int((box[0] + box[2]) / 2), y2), 4, color, -1)
        label = f"{name} {score:.2f}"
        (label_width, label_height), baseline = cv2.getTextSize(label, font, .55, 1)
        left = max(0, min(x1, width - label_width - 8))
        right = left + label_width + 8
        label_size = label_height + baseline + 6
        last_top = max(0, footer_top - label_size - 2)
        top = min(last_top, max(panel_height + 2, y1 - label_size))
        for other_left, other_top, other_right, other_bottom in label_regions:
            if left < other_right and right > other_left and top < other_bottom and top + label_size > other_top:
                top = min(last_top, other_bottom + 1)
        label_regions.append((left, top, right, top + label_size))
        cv2.rectangle(frame, (left, top), (right, top + label_size), (25, 25, 25), -1)
        cv2.putText(frame, label, (left + 4, top + label_height + 3),
                    font, .55, color, 1, cv2.LINE_AA)
    status = "WARNING" if warning else "SAFE"
    color = (40, 50, 245) if warning else (60, 220, 110)
    info = (f"Person {counts['person']}  |  Forklift {counts['forklift']}"
            f"  |  {1 / max(elapsed, 1e-9):.1f} inference FPS")
    cv2.rectangle(frame, (0, 0), (width, panel_height), (37, 27, 21), -1)
    cv2.rectangle(frame, (0, 0), (4, panel_height), color, -1)
    cv2.putText(frame, status, (12, line_height), font, scale, color, 2, cv2.LINE_AA)
    cv2.putText(frame, info, (12, 2 * line_height), font, scale, (235, 241, 248), 1, cv2.LINE_AA)
    cv2.rectangle(frame, (0, footer_top), (width, height - 1), (37, 27, 21), -1)
    cv2.putText(frame, caption, (12, height - 8), font, scale, (225, 233, 242), 1, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--source", required=True, help="Image, video, or webcam index")
    parser.add_argument("--zone", default="configs/zone.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--threads", type=int, default=6)
    confidence = parser.add_mutually_exclusive_group()
    confidence.add_argument("--conf", type=float, help="Shared confidence threshold (default 0.25)")
    confidence.add_argument("--operating-point", type=Path, help="Validation-selected class thresholds")
    parser.add_argument("--output", type=Path, help="Image path or MP4 path")
    parser.add_argument("--headless", action="store_true")
    args = parser.parse_args()
    if (args.threads < 1 or args.imgsz < 32
            or (args.conf is not None and not 0 <= args.conf <= 1)):
        parser.error("Expected positive threads, image size at least 32, and confidence in [0, 1]")
    if args.headless and not args.output:
        parser.error("--headless requires --output")
    if not args.weights.is_file():
        parser.error("Provide an existing two-class checkpoint")
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(args.threads)

    model = YOLO(args.weights)
    if {name.casefold() for name in model.names.values()} != {"person", "forklift"}:
        parser.error("Expected a checkpoint with Person and Forklift classes")
    shared = args.conf if args.conf is not None else .25
    thresholds = {"person": shared, "forklift": shared}
    if args.operating_point:
        point = json.loads(args.operating_point.read_text())
        if point["checkpoint_sha256"] != sha256(args.weights.read_bytes()).hexdigest():
            parser.error("Operating point belongs to a different checkpoint")
        thresholds = {name: float(point[f"{name}_confidence"]) for name in thresholds}
        if not all(0 <= value <= 1 for value in thresholds.values()):
            parser.error("Operating point confidence must be in [0, 1]")
    zone = load_zone(args.zone)
    if args.output:
        if args.output.resolve() == Path(args.source).resolve():
            parser.error("Output must differ from input")
        args.output.parent.mkdir(parents=True, exist_ok=True)

    def process(frame):
        start = time.perf_counter()
        result = model.predict(frame, imgsz=args.imgsz, conf=min(thresholds.values()), device=args.device,
                               rect=False, verbose=False, nms=False)[0]
        return annotate(frame, result, zone, time.perf_counter() - start, thresholds)

    if Path(args.source).suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}:
        frame = cv2.imread(args.source)
        if frame is None:
            parser.error("Could not decode image")
        rendered = process(frame)
        if args.output and not cv2.imwrite(str(args.output), rendered):
            raise OSError(f"Could not write {args.output}")
        if not args.headless:
            try:
                cv2.imshow("Warehouse Safety", rendered)
                cv2.waitKey(0)
            finally:
                cv2.destroyAllWindows()
        return

    capture = cv2.VideoCapture(int(args.source) if args.source.isdecimal() else args.source)
    writer = None
    try:
        if not capture.isOpened():
            parser.error("Could not open video or camera")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            fps = 30
        frames = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames += 1
            rendered = process(frame)
            if args.output:
                if writer is None:
                    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise OSError(f"Could not open output video {args.output}")
                writer.write(rendered)
            if not args.headless:
                cv2.imshow("Warehouse Safety", rendered)
                if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                    break
        if frames == 0:
            raise OSError("Source returned no frames")
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
