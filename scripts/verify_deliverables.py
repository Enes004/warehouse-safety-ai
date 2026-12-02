"""Verify document pages, Turkish text, speaker notes, and the annotated video."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
from xml.etree import ElementTree

import cv2
import numpy as np
from pptx import Presentation


def run_text(*command):
    return subprocess.check_output(command, text=True)


def verify_pdf(path, count, required):
    info = run_text("pdfinfo", str(path))
    pages = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
    if pages not in count:
        raise ValueError(f"Unexpected page count {pages}: {path}")
    document = run_text("pdftotext", "-layout", str(path), "-")
    if "\ufffd" in document or any(term not in document for term in required):
        raise ValueError(f"Missing Turkish terms or replacement glyphs: {path}")
    layout = run_text("pdftotext", "-bbox", str(path), "-")
    tag = "{http://www.w3.org/1999/xhtml}"
    page_nodes = ElementTree.fromstring(layout).findall(f".//{tag}page")
    for page in page_nodes:
        if not page.findall(f"{tag}word"):
            raise ValueError(f"Blank PDF page: {path}")
        width, height = (float(page.get(axis)) for axis in ("width", "height"))
        for word in page.findall(f"{tag}word"):
            x0, x1, y0, y1 = (float(word.get(axis)) for axis in ("xMin", "xMax", "yMin", "yMax"))
            if x0 < 5 or x1 > width - 5 or y0 < 5 or y1 > height - 5:
                raise ValueError(f"Clipped word {word.text!r}: {path}")
    return {"pages": pages, "sha256": sha256(path.read_bytes()).hexdigest()}


def video_states(path):
    capture = cv2.VideoCapture(str(path))
    counts = {"SAFE": 0, "WARNING": 0}
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            blue, green, red = np.mean(frame[8:37, :3], axis=(0, 1))
            if red > green * 1.45 and red > blue * 1.45:
                counts["WARNING"] += 1
            elif green > red * 1.45 and green > blue * 1.45:
                counts["SAFE"] += 1
            else:
                raise ValueError("Unreadable SAFE/WARNING indicator")
    finally:
        capture.release()
    if sum(counts.values()) != 84 or fps != 12:
        raise ValueError(f"Unexpected clip length or playback FPS: {path}")
    return {"display_states": counts, "fps": fps, "sha256": sha256(path.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    edition = parser.add_mutually_exclusive_group()
    edition.add_argument("--pilot", action="store_true")
    edition.add_argument("--interim", action="store_true")
    args = parser.parse_args()
    root = Path("docs")
    prefix = "Warehouse_Safety_"
    report = root / f"{prefix}Technical_Report_TR.pdf"
    guide = root / f"{prefix}Learning_Guide_TR.pdf"
    slide_pdf = root / f"{prefix}Presentation_TR.pdf"
    slide_pptx = slide_pdf.with_suffix(".pptx")
    summary = {
        str(report): verify_pdf(report, range(15, 22), ("Öz", "ş", "ÖĞRENCİ")),
        str(guide): verify_pdf(guide, range(20, 32), ("öğrenci", "Ağırlık", "48.")),
        str(slide_pdf): verify_pdf(slide_pdf, (10,), ("Öğrenci", "Canlı demo", "eşiği")),
    }
    slides = Presentation(slide_pptx).slides
    if len(slides) != 10:
        raise ValueError("Expected ten editable slides")
    if any(len(slide.notes_slide.notes_text_frame.text.strip()) < 80 for slide in slides):
        raise ValueError("Missing speaker notes")
    summary[str(slide_pptx)] = {"slides": 10, "slides_with_notes": 10,
                                "sha256": sha256(slide_pptx.read_bytes()).hexdigest()}
    output = Path("results/pilot_thresholds" if args.pilot else "results/three_seed")
    if args.interim:
        output /= "interim"
    video = output / "demo/annotated.mp4"
    image = output / "demo/held_out.jpg"
    if cv2.imread(str(image)) is None:
        raise ValueError(f"Could not decode annotated image {image}")
    summary[str(video)] = video_states(video)
    summary[str(image)] = {"sha256": sha256(image.read_bytes()).hexdigest()}
    (output / "deliverable_qa.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
