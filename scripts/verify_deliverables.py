"""Verify document pages, Turkish text, student metadata, speaker notes, and annotated demo media."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from xml.etree import ElementTree

import cv2
import numpy as np
from pptx import Presentation


def run_text(*command):
    return subprocess.check_output(command, text=True, encoding="utf-8")


def _verify_pdf_poppler(path, count, required):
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
    return pages


def _verify_pdf_pymupdf(path, count, required):
    import pymupdf

    with pymupdf.open(path) as doc:
        pages = len(doc)
        if pages not in count:
            raise ValueError(f"Unexpected page count {pages}: {path}")
        full_text = []
        for index, page in enumerate(doc, 1):
            full_text.append(page.get_text("text"))
            words = page.get_text("words")
            if not words:
                raise ValueError(f"Blank PDF page {index}: {path}")
            width, height = page.rect.width, page.rect.height
            for x0, y0, x1, y1, text, *_ in words:
                if x0 < 5 or x1 > width - 5 or y0 < 5 or y1 > height - 5:
                    raise ValueError(f"Clipped word {text!r} on page {index}: {path}")
        joined = "\n".join(full_text)
        if "\ufffd" in joined or any(term not in joined for term in required):
            missing = [term for term in required if term not in joined]
            raise ValueError(f"Missing required terms {missing} or replacement glyphs: {path}")
    return pages


def verify_pdf(path, count, required):
    if shutil.which("pdfinfo") and shutil.which("pdftotext"):
        pages = _verify_pdf_poppler(path, count, required)
    else:
        pages = _verify_pdf_pymupdf(path, count, required)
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
    parser.add_argument("--qa-out", type=Path, default=Path("docs/deliverable_qa.json"))
    args = parser.parse_args()
    root = Path("docs")
    prefix = "Warehouse_Safety_"
    report = root / f"{prefix}Technical_Report_TR.pdf"
    guide = root / f"{prefix}Learning_Guide_TR.pdf"
    slide_pdf = root / f"{prefix}Presentation_TR.pdf"
    slide_pptx = slide_pdf.with_suffix(".pptx")
    identity_terms = (
        "İstanbul Medeniyet Üniversitesi",
        "Sümeyye Aslan",
        "26120205088",
        "Enes Satıcı",
        "24120205022",
    )
    summary = {
        report.as_posix(): verify_pdf(report, range(15, 22), ("Öz", "ş", "Öğrenci", *identity_terms)),
        guide.as_posix(): verify_pdf(guide, range(20, 32), ("öğrenci", "Ağırlık", "48.", *identity_terms)),
        slide_pdf.as_posix(): verify_pdf(slide_pdf, (10,), ("Öğrenci", "Canlı Demo", "eşiği", *identity_terms)),
    }
    slides = Presentation(slide_pptx).slides
    if len(slides) != 10:
        raise ValueError("Expected ten editable slides")
    note_lengths = [len(slide.notes_slide.notes_text_frame.text.strip()) for slide in slides]
    if any(length < 80 for length in note_lengths):
        raise ValueError(f"Missing or short speaker notes: {note_lengths}")
    slide1_text = "\n".join(shape.text for shape in slides[0].shapes if shape.has_text_frame)
    if any(term not in slide1_text for term in identity_terms):
        raise ValueError("Slide 1 is missing required institution or student identity details")
    summary[slide_pptx.as_posix()] = {
        "slides": 10,
        "slides_with_notes": 10,
        "min_note_chars": min(note_lengths),
        "sha256": sha256(slide_pptx.read_bytes()).hexdigest(),
    }
    output = Path("results/pilot_thresholds" if args.pilot else "results/three_seed")
    if args.interim:
        output /= "interim"
    video = output / "demo/annotated.mp4"
    image = output / "demo/held_out.jpg"
    if cv2.imread(str(image)) is None:
        raise ValueError(f"Could not decode annotated image {image}")
    summary[video.as_posix()] = video_states(video)
    summary[image.as_posix()] = {"sha256": sha256(image.read_bytes()).hexdigest()}
    args.qa_out.parent.mkdir(parents=True, exist_ok=True)
    args.qa_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
