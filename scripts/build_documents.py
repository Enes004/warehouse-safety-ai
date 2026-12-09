"""Build Turkish technical report, learning guide, and 10-slide presentation from measured JSON data."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from xml.sax.saxutils import escape

import matplotlib
from PIL import Image as PILImage
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.util import Emu, Pt
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)


TEAL_HEX = "#006C64"
DARK_HEX = "#17293D"
MUTED_HEX = "#475A70"
BG_HEX = "#F7FAFB"
CARD_A_HEX = "#E8F3F2"
CARD_B_HEX = "#EDF2F6"
ROW_ALT_HEX = "#EFF5F8"

TEAL_RL = colors.HexColor(TEAL_HEX)
DARK_RL = colors.HexColor(DARK_HEX)
MUTED_RL = colors.HexColor(MUTED_HEX)
ROW_ALT_RL = colors.HexColor(ROW_ALT_HEX)
CODE_BG_RL = colors.HexColor("#F3F7F9")
LINE_RL = colors.HexColor("#D5E0E8")

TEAL_PPT = RGBColor(0x00, 0x6C, 0x64)
DARK_PPT = RGBColor(0x17, 0x29, 0x3D)
MUTED_PPT = RGBColor(0x47, 0x5A, 0x70)
BG_PPT = RGBColor(0xF7, 0xFA, 0xFB)
CARD_A_PPT = RGBColor(0xE8, 0xF3, 0xF2)
CARD_B_PPT = RGBColor(0xED, 0xF2, 0xF6)
ROW_ALT_PPT = RGBColor(0xEF, 0xF5, 0xF8)
WHITE_PPT = RGBColor(0xFF, 0xFF, 0xFF)
LINE_PPT = RGBColor(0xCB, 0xD8, 0xE2)
SUBTLE_BOX_PPT = RGBColor(0xF3, 0xF7, 0xF9)
RIGHT_PANEL_PPT = RGBColor(0xEC, 0xF4, 0xF3)


def register_fonts():
    ttf_dir = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    mapping = {
        "DejaVuSans": ttf_dir / "DejaVuSans.ttf",
        "DejaVuSans-Bold": ttf_dir / "DejaVuSans-Bold.ttf",
        "DejaVuSansMono": ttf_dir / "DejaVuSansMono.ttf",
    }
    for name, path in mapping.items():
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(path)))


def tr_num(value: float, digits: int = 3, signed: bool = False) -> str:
    fmt = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return fmt.replace(".", ",")


def tr_int(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def load_context(mode: str):
    audit = json.loads(Path("results/audit_curated/audit.json").read_text(encoding="utf-8"))
    arch416 = json.loads(Path("results/architecture.json").read_text(encoding="utf-8"))
    arch640 = json.loads(Path("results/architecture_640.json").read_text(encoding="utf-8"))

    if mode == "pilot":
        base = Path("results/experiment")
        thresh_dir = Path("results/pilot_thresholds")
        edition_title = "Pilot deney • Seed 42"
        edition_note = "İki pilot koşu (seed 42) 35 epoch tamamladı. Model ve eşik validation üzerinde seçildi."
    elif mode == "interim":
        base = Path("results/three_seed/interim")
        thresh_dir = base / "thresholds"
        edition_title = "Ara değerlendirme • İki eşleştirilmiş seed"
        edition_note = "Dört koşu (seed 0 ve 1) 35 epoch tamamladı. Model ve eşik validation üzerinde seçildi."
    else:
        base = Path("results/three_seed")
        thresh_dir = base / "thresholds"
        edition_title = "Tam deney • Üç eşleştirilmiş seed"
        edition_note = "Altı koşu 35 epoch tamamladı. Model ve confidence eşiği validation üzerinde seçildi."

    selection = json.loads((base / "selection.json").read_text(encoding="utf-8"))
    training = json.loads((base / "training.json").read_text(encoding="utf-8"))
    op = json.loads((thresh_dir / "operating_point.json").read_text(encoding="utf-8"))
    test_op = json.loads((thresh_dir / "test_operating_point.json").read_text(encoding="utf-8"))

    winner = selection["experiment"]
    val_win = training[winner]["validation_map50_95"]
    p_thr = op["person_confidence"]

    if mode == "pilot":
        test_metrics = json.loads((base / "test/metrics.json").read_text(encoding="utf-8"))
        summary = None
        edition_summary = (
            f"Bu pilot sürümde validation kazananı {winner} (validation mAP50–95 = {tr_num(val_win, 4)}) "
            f"ve person confidence eşiği {tr_num(p_thr, 2)} olarak seçildi."
        )
    else:
        summary = json.loads((base / "test/summary.json").read_text(encoding="utf-8"))
        test_metrics = json.loads((base / "test/metrics.json").read_text(encoding="utf-8"))
        off_m = summary["groups"]["A"]["map50_95"]
        on_m = summary["groups"]["B"]["map50_95"]
        diff_m = summary["groups"]["B_minus_A"]["map50_95"]
        edition_summary = (
            f"Bu belgede ele alınan validation kazananı {winner} (validation mAP50–95 = {tr_num(val_win, 4)}) "
            f"ve person confidence eşiği {tr_num(p_thr, 2)} olarak seçildi. Dondurulmuş 42 görüntülük test "
            f"kümesinde mAP50–95 ortalaması veri artırma kapalı (A) grupta {tr_num(off_m['mean'], 3)} ± "
            f"{tr_num(off_m['sample_sd'], 3)}, açık (B) grupta {tr_num(on_m['mean'], 3)} ± "
            f"{tr_num(on_m['sample_sd'], 3)} ve eşleştirilmiş fark {tr_num(diff_m['mean'], 3, signed=True)} ± "
            f"{tr_num(diff_m['sample_sd'], 3)} olarak ölçüldü."
        )

    return {
        "mode": mode,
        "audit": audit,
        "arch416": arch416,
        "arch640": arch640,
        "selection": selection,
        "training": training,
        "op": op,
        "test_op": test_op,
        "summary": summary,
        "test_metrics": test_metrics,
        "edition_title": edition_title,
        "edition_note": edition_note,
        "edition_summary": edition_summary,
    }


def build_tables_data(ctx):
    splits = ctx["audit"]["splits"]
    t_splits = [["Bölüm", "Görüntü", "Forklift", "Person", "Toplam kutu"]]
    tot_img = tot_f = tot_p = 0
    for key, label in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        s = splits[key]
        f_cnt = s["annotations"]["forklift"]
        p_cnt = s["annotations"]["person"]
        tot_img += s["images"]
        tot_f += f_cnt
        tot_p += p_cnt
        t_splits.append([label, str(s["images"]), str(f_cnt), str(p_cnt), str(f_cnt + p_cnt)])
    t_splits.append(["Toplam", str(tot_img), str(tot_f), str(tot_p), str(tot_f + tot_p)])

    pre416 = ctx["arch416"]["pretrained"]
    tr416 = ctx["arch416"]["transfer"]
    pre640 = ctx["arch640"]["pretrained"]
    tr640 = ctx["arch640"]["transfer"]
    t_arch = [
        ["Graf", "Blok", "Leaf", "Tümü", "Conv2d", "Parametre", "GFLOPs (416 / 640)"],
        [
            f"COCO ({pre416['classes']})",
            str(pre416["top_level_blocks"]),
            str(pre416["leaf_modules"]),
            str(pre416["all_modules_including_root"]),
            str(pre416["conv2d"]),
            tr_int(pre416["trainable_parameters"]),
            f"{tr_num(pre416['gflops'], 3)} / {tr_num(pre640['gflops'], 3)}",
        ],
        [
            f"Transfer ({tr416['classes']})",
            str(tr416["top_level_blocks"]),
            str(tr416["leaf_modules"]),
            str(tr416["all_modules_including_root"]),
            str(tr416["conv2d"]),
            tr_int(tr416["trainable_parameters"]),
            f"{tr_num(tr416['gflops'], 3)} / {tr_num(tr640['gflops'], 3)}",
        ],
    ]

    t_hyper = [
        ["Ayar", "Değer", "Gerekçe"],
        ["Epoch / batch / input", "35 / 8 / 416²", "Sabit CPU bütçesi"],
        ["Optimizer / momentum", "SGD / 0,937", "Kontrollü güncelleme"],
        ["LR / final LR fraction", "0,01 / 0,01", "Doğrusal azalma (linear decay)"],
        ["Warm-up / weight decay", "3 epoch / 0,0005", "İlk adımlar ve regularization"],
        ["AMP / workers / threads", "Kapalı / 0 / 6", "CPU, FP32, tek yükleyici süreci"],
        ["Loss gain", "7,5 / 0,5 / 1,5", "CIoU / BCE / normalize L1"],
    ]

    run_order = [k for k in ("A0", "A1", "A2", "B0", "B1", "B2", "A", "B") if k in ctx["training"]]
    t_val = [["Koşu", "Validation mAP50–95", "Epoch", "Süre (dk)"]]
    for k in run_order:
        r = ctx["training"][k]
        t_val.append([k, tr_num(r["validation_map50_95"], 4), str(r["epochs_run"]), tr_num(r["seconds"] / 60.0, 2)])

    t_ind = [["Koşu", "P", "R", "Macro F1", "mAP50", "mAP50–95", "ms", "FPS"]]
    t_cls = [["Koşu", "Person AP50", "Person AP50–95", "Forklift AP50", "Forklift AP50–95"]]
    for k in run_order:
        m = ctx["test_metrics"][k]
        t_ind.append([
            k,
            tr_num(m["precision_macro"], 3),
            tr_num(m["recall_macro"], 3),
            tr_num(m["f1_macro"], 3),
            tr_num(m["map50"], 3),
            tr_num(m["map50_95"], 3),
            tr_num(m["latency"]["mean_ms"], 2),
            tr_num(m["latency"]["fps"], 2),
        ])
        pc = m["per_class"]
        t_cls.append([
            k,
            tr_num(pc["person"]["map50"], 3),
            tr_num(pc["person"]["map50_95"], 3),
            tr_num(pc["forklift"]["map50"], 3),
            tr_num(pc["forklift"]["map50_95"], 3),
        ])

    t_groups = [["Metrik", "OFF mean ± SD", "ON mean ± SD", "ON − OFF mean ± SD"]]
    t_deltas = [["Metrik", "B0 − A0", "B1 − A1", "B2 − A2"]]
    if ctx["summary"] is not None:
        g = ctx["summary"]["groups"]
        d = ctx["summary"]["paired_differences"]
        metric_rows = [
            ("precision_macro", "P", 3),
            ("recall_macro", "R", 3),
            ("f1_macro", "Macro F1", 3),
            ("map50", "mAP50", 3),
            ("map50_95", "mAP50–95", 3),
            ("person_ap50", "Person AP50", 3),
            ("person_ap50_95", "Person AP50–95", 3),
            ("forklift_ap50", "Forklift AP50", 3),
            ("forklift_ap50_95", "Forklift AP50–95", 3),
            ("latency_ms", "ms", 3),
            ("fps", "FPS", 3),
        ]
        seeds = sorted(d.keys())
        t_deltas = [["Metrik", *[f"B{s} − A{s}" for s in seeds]]]
        for key, label, dg in metric_rows:
            t_groups.append([
                label,
                f"{tr_num(g['A'][key]['mean'], dg)} ± {tr_num(g['A'][key]['sample_sd'], dg)}",
                f"{tr_num(g['B'][key]['mean'], dg)} ± {tr_num(g['B'][key]['sample_sd'], dg)}",
                f"{tr_num(g['B_minus_A'][key]['mean'], dg)} ± {tr_num(g['B_minus_A'][key]['sample_sd'], dg)}",
            ])
            t_deltas.append([label, *[tr_num(d[s][key], 3) for s in seeds]])
    else:
        for label in ("mAP50", "mAP50–95"):
            k = "map50" if label == "mAP50" else "map50_95"
            a_v = ctx["test_metrics"]["A"][k]
            b_v = ctx["test_metrics"]["B"][k]
            t_groups.append([label, tr_num(a_v, 3), tr_num(b_v, 3), tr_num(b_v - a_v, 3, signed=True)])
            t_deltas = [["Metrik", "B − A"], [label, tr_num(b_v - a_v, 3, signed=True)]]

    v_orig = ctx["op"]["validation"]["original"]
    v_sel = ctx["op"]["validation"]["selected"]
    te_orig = ctx["test_op"]["original"]
    te_sel = ctx["test_op"]["selected"]
    t_thresh = [["Bölüm", "Eşik", "TP", "FP", "FN", "P", "R", "F1", "F2"]]
    for split_name, row in (("Validation", v_orig), ("Validation", v_sel), ("Test", te_orig), ("Test", te_sel)):
        t_thresh.append([
            split_name,
            tr_num(row["threshold"], 2),
            str(row["tp"]),
            str(row["fp"]),
            str(row["fn"]),
            tr_num(row["precision"], 3),
            tr_num(row["recall"], 3),
            tr_num(row["f1"], 3),
            tr_num(row["f2"], 3),
        ])

    return {
        "DATASET_SPLITS": t_splits,
        "ARCHITECTURE_SUMMARY": t_arch,
        "HYPERPARAMETERS": t_hyper,
        "VALIDATION_RUNS": t_val,
        "INDIVIDUAL_TEST": t_ind,
        "INDIVIDUAL_CLASS_AP": t_cls,
        "PAIRED_GROUPS": t_groups,
        "PAIRED_DELTAS": t_deltas,
        "THRESHOLD_COMPARISON": t_thresh,
    }


def rl_table(rows, total_width=487.0):
    ncols = len(rows[0])
    weights = []
    for c in range(ncols):
        max_len = max(len(str(r[c])) for r in rows)
        weights.append(max(max_len, 4))
    w_sum = sum(weights)
    col_widths = [total_width * w / w_sum for w in weights]

    tbl = Table(rows, colWidths=col_widths, hAlign="LEFT")
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), TEAL_RL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "DejaVuSans-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8.2),
        ("FONTNAME", (0, 1), (-1, -1), "DejaVuSans"),
        ("FONTSIZE", (0, 1), (-1, -1), 8.2),
        ("TEXTCOLOR", (0, 1), (-1, -1), DARK_RL),
        ("TOPPADDING", (0, 0), (-1, -1), 4.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 5.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5.5),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
    ]
    for r_idx in range(1, len(rows)):
        if r_idx % 2 == 0:
            cmds.append(("BACKGROUND", (0, r_idx), (-1, r_idx), ROW_ALT_RL))
    tbl.setStyle(TableStyle(cmds))
    return tbl


def scaled_image(path_str: str, *, width: float = None, height: float = None) -> Image:
    p = Path(path_str)
    with PILImage.open(p) as im:
        iw, ih = im.size
    if width is not None and height is None:
        height = width * ih / iw
    elif height is not None and width is None:
        width = height * iw / ih
    return Image(str(p), width=width, height=height)


def parse_and_build_pdf(source_path: Path, out_pdf: Path, doc_label: str, ctx: dict, tables: dict):
    raw = source_path.read_text(encoding="utf-8")
    raw = (
        raw.replace("{{EDITION_TITLE}}", ctx["edition_title"])
        .replace("{{EDITION_NOTE}}", ctx["edition_note"])
        .replace("{{EDITION_SUMMARY}}", ctx["edition_summary"])
    )

    styles = {
        "h1": ParagraphStyle(
            "H1", fontName="DejaVuSans-Bold", fontSize=24.0, leading=28.5,
            textColor=DARK_RL, spaceAfter=10,
        ),
        "h2": ParagraphStyle(
            "H2", fontName="DejaVuSans-Bold", fontSize=12.2, leading=15.5,
            textColor=TEAL_RL, spaceBefore=7, spaceAfter=4,
        ),
        "p": ParagraphStyle(
            "Body", fontName="DejaVuSans", fontSize=9.6, leading=14.0,
            textColor=DARK_RL, spaceAfter=6.5,
        ),
        "p_bold": ParagraphStyle(
            "BodyBold", fontName="DejaVuSans-Bold", fontSize=9.6, leading=13.2,
            textColor=DARK_RL, spaceBefore=3, spaceAfter=1.5,
        ),
        "li": ParagraphStyle(
            "ListItem", fontName="DejaVuSans", fontSize=9.4, leading=12.8,
            textColor=DARK_RL, leftIndent=12, spaceAfter=1.8,
        ),
        "cap": ParagraphStyle(
            "Cap", fontName="DejaVuSans", fontSize=7.9, leading=10.8,
            textColor=MUTED_RL, spaceBefore=2, spaceAfter=6,
        ),
        "code": ParagraphStyle(
            "Code", fontName="DejaVuSansMono", fontSize=7.9, leading=11.0,
            textColor=DARK_RL, backColor=CODE_BG_RL, borderPadding=5,
            leftIndent=6, rightIndent=6, spaceBefore=3, spaceAfter=7,
        ),
    }

    pages = [blk.strip() for blk in raw.split("=== PAGE ===") if blk.strip()]
    story = []

    for p_idx, page_text in enumerate(pages):
        lines = page_text.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            if not line.strip():
                i += 1
                continue
            if line.startswith("H1: "):
                story.append(Paragraph(escape(line[4:].strip()), styles["h1"]))
            elif line.startswith("H2: "):
                story.append(Paragraph(escape(line[4:].strip()), styles["h2"]))
            elif line.startswith("P: "):
                story.append(Paragraph(escape(line[3:].strip()), styles["p"]))
            elif line.startswith("P_BOLD: "):
                story.append(Paragraph(escape(line[8:].strip()), styles["p_bold"]))
            elif line.startswith("LI: "):
                story.append(Paragraph("•  " + escape(line[4:].strip()), styles["li"]))
            elif line.startswith("TABLE: "):
                t_key = line[7:].strip()
                story.append(Spacer(1, 2))
                story.append(rl_table(tables[t_key]))
                story.append(Spacer(1, 6))
            elif line.startswith("IMG: "):
                parts = [x.strip() for x in line[5:].split("|")]
                img_path = parts[0]
                opts = dict(item.split("=", 1) for item in parts[1:] if "=" in item)
                w = float(opts["w"]) if "w" in opts else None
                h = float(opts["h"]) if "h" in opts else None
                img_flow = scaled_image(img_path, width=w, height=h)
                img_flow.hAlign = "LEFT"
                story.append(Spacer(1, 2))
                story.append(img_flow)
                if "cap" in opts:
                    story.append(Paragraph(escape(opts["cap"]), styles["cap"]))
            elif line.startswith("IMG_PAIR: "):
                parts = [x.strip() for x in line[10:].split("|")]
                p1, p2 = parts[0], parts[1]
                opts = dict(item.split("=", 1) for item in parts[2:] if "=" in item)
                h = float(opts.get("h", "165"))
                im1 = scaled_image(p1, height=h)
                im2 = scaled_image(p2, height=h)
                row_tbl = Table([[im1, im2]], colWidths=[243.5, 243.5], hAlign="LEFT")
                row_tbl.setStyle(TableStyle([
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]))
                story.append(Spacer(1, 2))
                story.append(row_tbl)
                if "cap" in opts:
                    story.append(Paragraph(escape(opts["cap"]), styles["cap"]))
            elif line.startswith("IMG_TRIPLE: "):
                parts = [x.strip() for x in line[12:].split("|")]
                p1, p2, p3 = parts[0], parts[1], parts[2]
                opts = dict(item.split("=", 1) for item in parts[3:] if "=" in item)
                h = float(opts.get("h", "114"))
                im1 = scaled_image(p1, height=h)
                im2 = scaled_image(p2, height=h)
                im3 = scaled_image(p3, height=h)
                row_tbl = Table([[im1, im2, im3]], colWidths=[162.3, 162.3, 162.3], hAlign="LEFT")
                row_tbl.setStyle(TableStyle([
                    ("LEFTPADDING", (0, 0), (-1, -1), 0),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 0),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ]))
                story.append(Spacer(1, 2))
                story.append(row_tbl)
                if "cap" in opts:
                    story.append(Paragraph(escape(opts["cap"]), styles["cap"]))
            elif line.startswith("CODE: "):
                code_lines = [line[6:]]
                while i + 1 < len(lines) and not lines[i + 1].startswith(
                    ("H1: ", "H2: ", "P: ", "P_BOLD: ", "LI: ", "TABLE: ", "IMG: ", "IMG_PAIR: ", "IMG_TRIPLE: ", "CODE: ")
                ):
                    i += 1
                    code_lines.append(lines[i])
                story.append(Preformatted("\n".join(code_lines), styles["code"]))
            i += 1
        if p_idx < len(pages) - 1:
            story.append(PageBreak())

    page_w, page_h = A4

    def on_page(canvas, doc):
        canvas.saveState()
        canvas.setFillColor(TEAL_RL)
        canvas.rect(0, page_h - 10, page_w, 10, stroke=0, fill=1)
        canvas.setFont("DejaVuSans-Bold", 8.0)
        canvas.drawString(48, page_h - 30, "WAREHOUSE SAFETY AI")
        canvas.setFont("DejaVuSans", 8.0)
        canvas.setFillColor(MUTED_RL)
        canvas.drawRightString(page_w - 48, page_h - 30, doc_label)

        canvas.setStrokeColor(LINE_RL)
        canvas.setLineWidth(0.6)
        canvas.line(48, 38, page_w - 48, 38)
        canvas.drawString(48, 24, "İstanbul Medeniyet Üniversitesi · Derin Öğrenme Dönem Projesi")
        canvas.drawRightString(page_w - 48, 24, f"{doc.page:02d}")
        canvas.restoreState()

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    doc = BaseDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=54,
        rightMargin=54,
        topMargin=60,
        bottomMargin=48,
        title=doc_label,
        author="Sümeyye Aslan, Enes Satıcı",
    )
    frame = Frame(54, 48, page_w - 108, page_h - 108, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=on_page)])
    doc.build(story)


def _add_rect(slide, left, top, width, height, fill_rgb):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Emu(left), Emu(top), Emu(width), Emu(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_rgb
    shape.line.fill.background()
    return shape


def _add_text(slide, left, top, width, height, lines, *, size_pt=18, bold=False, color=DARK_PPT,
              align=PP_ALIGN.LEFT, space_after_pt=10, vertical_anchor=None):
    box = slide.shapes.add_textbox(Emu(left), Emu(top), Emu(width), Emu(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = Emu(0)
    tf.auto_size = MSO_AUTO_SIZE.NONE
    if vertical_anchor is not None:
        tf.vertical_anchor = vertical_anchor
    if isinstance(lines, str):
        lines = [lines]
    for idx, text in enumerate(lines):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space_after_pt)
        run = p.add_run()
        run.text = text
        run.font.name = "DejaVu Sans"
        run.font.size = Pt(size_pt)
        run.font.bold = bold
        run.font.color.rgb = color
    return box


def _add_fitted_picture(slide, img_path: str, box_left: int, box_top: int, box_w: int, box_h: int):
    with PILImage.open(img_path) as im:
        iw, ih = im.size
    scale = min(box_w / iw, box_h / ih)
    w = int(iw * scale)
    h = int(ih * scale)
    left = box_left + (box_w - w) // 2
    top = box_top + (box_h - h) // 2
    return slide.shapes.add_picture(str(img_path), Emu(left), Emu(top), width=Emu(w), height=Emu(h))


def build_presentation(pres_json: Path, out_pptx: Path, ctx: dict):
    spec = json.loads(pres_json.read_text(encoding="utf-8"))
    prs = Presentation()
    prs.slide_width = Emu(12191695)
    prs.slide_height = Emu(6858000)
    blank = prs.slide_layouts[6]

    slides_data = spec["slides"]
    total = len(slides_data)

    for s_data in slides_data:
        slide = prs.slides.add_slide(blank)
        num = s_data["number"]
        section = s_data.get("section", "")

        # Background and top bar
        _add_rect(slide, 0, 0, 12191695, 6858000, BG_PPT)
        _add_rect(slide, 0, 0, 12191695, 109728, TEAL_PPT)

        layout = s_data["layout"]

        if layout == "cover_split":
            left = s_data["left_block"]
            right = s_data["right_block"]
            sec_heading_pt = 16.0

            # Left panel (Project Title + 1. Problem Tanımı)
            lx, ly, lw, lh = 540000, 300000, 5340000, 5940000
            _add_rect(slide, lx, ly, lw, lh, WHITE_PPT)
            _add_rect(slide, lx, ly, 50000, lh, TEAL_PPT)

            pad_x = lx + 230000
            inner_w = lw - 400000

            _add_text(
                slide, pad_x, ly + 170000, inner_w, 240000,
                left["university"], size_pt=12.5, bold=True, color=TEAL_PPT, space_after_pt=0,
            )
            _add_text(
                slide, pad_x, ly + 415000, inner_w, 220000,
                f"{left['department']}  ·  {left['course']}",
                size_pt=10.8, bold=False, color=MUTED_PPT, space_after_pt=0,
            )
            _add_text(
                slide, pad_x, ly + 690000, inner_w, 820000,
                left["project_title"], size_pt=16.5, bold=True, color=DARK_PPT, space_after_pt=0,
            )
            _add_rect(slide, pad_x, ly + 1570000, inner_w, 12700, LINE_PPT)

            _add_text(
                slide, pad_x, ly + 1680000, inner_w, 210000,
                left["section_label"], size_pt=10.0, bold=True, color=MUTED_PPT, space_after_pt=0,
            )
            # Section Heading: Problem Tanımı (exact same font, size, bold, color as Öğrenci Bilgileri & Görev Dağılımı)
            _add_text(
                slide, pad_x, ly + 1900000, inner_w, 330000,
                left["heading"], size_pt=sec_heading_pt, bold=True, color=TEAL_PPT, space_after_pt=0,
            )

            items = left["items"]
            item_y = ly + 2310000
            avail_item_h = 3460000
            item_gap = 85000
            item_h = (avail_item_h - item_gap * (len(items) - 1)) // len(items)
            for idx, item_txt in enumerate(items):
                iy = item_y + idx * (item_h + item_gap)
                _add_rect(slide, pad_x, iy, inner_w, item_h, SUBTLE_BOX_PPT)
                _add_rect(slide, pad_x, iy, 38000, item_h, TEAL_PPT)
                _add_text(
                    slide, pad_x + 135000, iy + 30000, inner_w - 220000, item_h - 60000,
                    item_txt, size_pt=10.8, bold=False, color=DARK_PPT,
                    space_after_pt=0, vertical_anchor=MSO_ANCHOR.MIDDLE,
                )

            # Vertical visual divider between left and right blocks
            _add_rect(slide, 6057000, ly + 180000, 15875, lh - 360000, LINE_PPT)

            # Right panel (Öğrenci Bilgileri ve Görev Dağılımı in the same block)
            rx, ry, rw, rh = 6250000, 300000, 5401695, 5940000
            _add_rect(slide, rx, ry, rw, rh, RIGHT_PANEL_PPT)
            r_pad_x = rx + 240000
            r_inner_w = rw - 480000

            # Section Heading: Öğrenci Bilgileri (identical font, size, bold, color)
            _add_text(
                slide, r_pad_x, ry + 190000, r_inner_w, 330000,
                right["students_heading"], size_pt=sec_heading_pt, bold=True, color=TEAL_PPT, space_after_pt=0,
            )
            stu_y = ry + 590000
            stu_h = 980000
            _add_rect(slide, r_pad_x, stu_y, r_inner_w, stu_h, WHITE_PPT)
            _add_rect(slide, r_pad_x, stu_y, 38000, stu_h, TEAL_PPT)
            _add_text(
                slide, r_pad_x + 150000, stu_y + 80000, r_inner_w - 260000, stu_h - 160000,
                right["students"], size_pt=12.0, bold=False, color=DARK_PPT,
                space_after_pt=8, vertical_anchor=MSO_ANCHOR.MIDDLE,
            )
            _add_rect(slide, r_pad_x, ry + 1740000, r_inner_w, 12700, LINE_PPT)

            # Section Heading: Görev Dağılımı (identical font, size, bold, color)
            _add_text(
                slide, r_pad_x, ry + 1900000, r_inner_w, 330000,
                right["roles_heading"], size_pt=sec_heading_pt, bold=True, color=TEAL_PPT, space_after_pt=0,
            )

            assignments = right.get("assignments", [])
            if assignments:
                assign_y = ry + 2310000
                avail_assign_h = 3460000
                assign_gap = 160000
                card_h = (avail_assign_h - assign_gap * (len(assignments) - 1)) // len(assignments)
                for idx, entry in enumerate(assignments):
                    cy = assign_y + idx * (card_h + assign_gap)
                    _add_rect(slide, r_pad_x, cy, r_inner_w, card_h, WHITE_PPT)
                    _add_rect(slide, r_pad_x, cy, 38000, card_h, TEAL_PPT)
                    _add_text(
                        slide, r_pad_x + 150000, cy + 120000, r_inner_w - 260000, 280000,
                        entry["student"], size_pt=12.2, bold=True, color=DARK_PPT, space_after_pt=0,
                    )
                    _add_text(
                        slide, r_pad_x + 150000, cy + 440000, r_inner_w - 260000, card_h - 520000,
                        entry["tasks"], size_pt=11.5, bold=False, color=DARK_PPT, space_after_pt=6,
                    )

        else:
            # Header & Title for Slides 2..10
            header_txt = f"{spec['header']}  ·  {section}" if section else spec["header"]
            _add_text(slide, 658368, 310000, 10880000, 292608, header_txt, size_pt=11.5, bold=True, color=TEAL_PPT, space_after_pt=0)
            _add_text(slide, 658368, 740000, 10972800, 680000, s_data["title"], size_pt=28, bold=True, color=DARK_PPT, space_after_pt=0)

        if layout == "cards":
            cards = s_data["cards"]
            n = len(cards)
            start_y = 1600000
            avail_h = 4580000
            gap = 115000
            card_h = (avail_h - gap * (n - 1)) // n
            font_sz = 15.5 if n == 5 else 17.5
            for idx, text in enumerate(cards):
                cy = start_y + idx * (card_h + gap)
                _add_rect(slide, 676656, cy, 10826496, card_h, CARD_A_PPT if idx % 2 == 0 else CARD_B_PPT)
                _add_rect(slide, 676656, cy, 55000, card_h, TEAL_PPT)
                _add_text(
                    slide, 860000, cy + int(card_h * 0.08), 10460000, int(card_h * 0.84),
                    text, size_pt=font_sz, bold=(num == 1 and idx in (1, 2)), color=DARK_PPT,
                    space_after_pt=0, vertical_anchor=MSO_ANCHOR.MIDDLE,
                )

        elif layout == "split_single":
            _add_text(
                slide, 685800, 1740000, 4720000, 4300000,
                [f"•  {b}" for b in s_data["bullets"]],
                size_pt=16.5, bold=False, color=DARK_PPT, space_after_pt=14,
            )
            _add_rect(slide, 5580000, 1620000, 5930000, 4520000, WHITE_PPT)
            if s_data.get("layout_variant") == "dataset_collage":
                _add_fitted_picture(slide, s_data["image_top"], 5730000, 1720000, 5630000, 2120000)
                _add_fitted_picture(slide, s_data["image_bottom_left"], 5760000, 3920000, 2720000, 1850000)
                _add_fitted_picture(slide, s_data["image_bottom_right"], 8580000, 3920000, 2720000, 1850000)
            else:
                _add_fitted_picture(slide, s_data["image"], 5750000, 1740000, 5590000, 4000000)
            if s_data.get("caption"):
                _add_text(
                    slide, 5730000, 5830000, 5630000, 260000,
                    s_data["caption"], size_pt=8.5, color=MUTED_PPT, space_after_pt=0,
                )

        elif layout == "results_overview":
            _add_text(
                slide, 658368, 1520000, 10860000, 680000,
                s_data["summary_lines"], size_pt=13.5, bold=True, color=DARK_PPT, space_after_pt=5,
            )
            rows_data = s_data["table"]
            r_cnt, c_cnt = len(rows_data), len(rows_data[0])
            table_w = 6720000
            t_shape = slide.shapes.add_table(r_cnt, c_cnt, Emu(658368), Emu(2280000), Emu(table_w), Emu(3820000))
            table = t_shape.table
            col_ratios = [1.18, 0.78, 0.78, 1.06, 0.92, 1.22, 1.38, 1.42, 1.48]
            tot_r = sum(col_ratios)
            for ci, ratio in enumerate(col_ratios):
                table.columns[ci].width = Emu(int(table_w * ratio / tot_r))
            for ri, row in enumerate(rows_data):
                is_header = ri == 0
                is_winner = row[0].startswith("B1")
                for ci, val in enumerate(row):
                    cell = table.cell(ri, ci)
                    cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                    cell.margin_left = Emu(36000)
                    cell.margin_right = Emu(36000)
                    cell.fill.solid()
                    if is_header:
                        cell.fill.fore_color.rgb = TEAL_PPT
                    elif is_winner:
                        cell.fill.fore_color.rgb = CARD_A_PPT
                    elif ri % 2 == 0:
                        cell.fill.fore_color.rgb = ROW_ALT_PPT
                    else:
                        cell.fill.fore_color.rgb = WHITE_PPT
                    p = cell.text_frame.paragraphs[0]
                    p.alignment = PP_ALIGN.LEFT if ci == 0 else PP_ALIGN.CENTER
                    run = p.add_run()
                    run.text = val
                    run.font.name = "DejaVu Sans"
                    run.font.size = Pt(8.8 if is_header else 9.0)
                    run.font.bold = is_header or is_winner
                    run.font.color.rgb = WHITE_PPT if is_header else DARK_PPT

            _add_rect(slide, 7500000, 2280000, 4010000, 3860000, WHITE_PPT)
            _add_fitted_picture(slide, s_data["image_top"], 7590000, 2350000, 3830000, 1600000)
            _add_fitted_picture(slide, s_data["image_bottom"], 7590000, 4010000, 3830000, 1780000)
            _add_text(
                slide, 7590000, 5830000, 3830000, 270000,
                s_data["caption"], size_pt=7.8, color=MUTED_PPT, space_after_pt=0,
            )

        elif layout == "threshold_errors":
            _add_text(
                slide, 685800, 1740000, 4650000, 4300000,
                [f"•  {b}" for b in s_data["bullets"]],
                size_pt=15.5, bold=False, color=DARK_PPT, space_after_pt=13,
            )
            _add_rect(slide, 5480000, 1620000, 6030000, 4520000, WHITE_PPT)
            _add_fitted_picture(slide, s_data["image_top_left"], 5600000, 1720000, 3700000, 1880000)
            _add_fitted_picture(slide, s_data["image_top_right"], 9360000, 1720000, 2030000, 1880000)
            _add_fitted_picture(slide, s_data["image_bottom_left"], 5720000, 3720000, 2600000, 1820000)
            _add_fitted_picture(slide, s_data["image_bottom_right"], 8650000, 3720000, 2600000, 1820000)
            _add_text(slide, 5720000, 5570000, 2600000, 220000, "FP örneği (örtüşen ikinci kutu)", size_pt=9.0, bold=True, color=TEAL_PPT, space_after_pt=0)
            _add_text(slide, 8650000, 5570000, 2600000, 220000, "FN örneği (kabin içi ikinci kişi)", size_pt=9.0, bold=True, color=TEAL_PPT, space_after_pt=0)
            _add_text(slide, 5600000, 5830000, 5800000, 240000, s_data["caption"], size_pt=8.2, color=MUTED_PPT, space_after_pt=0)

        # Footer
        footer_left = f"{ctx['edition_title']}  ·  İstanbul Medeniyet Üniversitesi"
        _add_text(slide, 685800, 6428232, 9600000, 237744, footer_left, size_pt=9.5, color=MUTED_PPT, space_after_pt=0)
        _add_text(slide, 10762488, 6428232, 859536, 237744, f"{num:02d} / {total:02d}", size_pt=9.5, color=MUTED_PPT, align=PP_ALIGN.RIGHT, space_after_pt=0)

        # Speaker notes
        notes_frame = slide.notes_slide.notes_text_frame
        notes_frame.text = s_data["notes"]

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))


def export_pptx_to_pdf(pptx_path: Path, pdf_path: Path):
    pptx_abs = str(pptx_path.resolve())
    pdf_abs = str(pdf_path.resolve())
    pdf_path.unlink(missing_ok=True)

    soffice = shutil.which("libreoffice") or shutil.which("soffice")
    if soffice:
        subprocess.run(
            [soffice, "--headless", "--convert-to", "pdf", "--outdir", str(pdf_path.parent.resolve()), pptx_abs],
            check=True,
        )
        if pdf_path.is_file():
            return

    if sys.platform == "win32":
        ps_cmd = (
            "$pp = New-Object -ComObject PowerPoint.Application; "
            "try { "
            f"$pres = $pp.Presentations.Open('{pptx_abs}', $true, $false, $false); "
            f"$pres.SaveAs('{pdf_abs}', 32); "
            "$pres.Close() "
            "} finally { $pp.Quit() }"
        )
        subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], check=True)
        if pdf_path.is_file():
            return

    raise RuntimeError("Could not convert PPTX to PDF: neither LibreOffice nor PowerPoint COM is available.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    edition = parser.add_mutually_exclusive_group()
    edition.add_argument("--pilot", action="store_true")
    edition.add_argument("--interim", action="store_true")
    parser.add_argument("--presentation-only", action="store_true",
                        help="Rebuild only the PPTX and presentation PDF without touching report/guide PDFs")
    parser.add_argument("--skip-guide", action="store_true",
                        help="Skip rebuilding Warehouse_Safety_Learning_Guide_TR.pdf")
    parser.add_argument("--skip-presentation", action="store_true",
                        help="Skip rebuilding PPTX and presentation PDF")
    args = parser.parse_args()

    mode = "pilot" if args.pilot else ("interim" if args.interim else "full")
    register_fonts()

    if not Path("docs/figures/architecture_flow.png").is_file():
        from scripts.document_figures import main as build_figs
        build_figs()

    ctx = load_context(mode)
    docs = Path("docs")
    if not args.presentation_only:
        tables = build_tables_data(ctx)
        parse_and_build_pdf(
            docs / "Technical_Report_TR.txt",
            docs / "Warehouse_Safety_Technical_Report_TR.pdf",
            "Teknik rapor",
            ctx,
            tables,
        )
        if not args.skip_guide:
            parse_and_build_pdf(
                docs / "Learning_Guide_TR.txt",
                docs / "Warehouse_Safety_Learning_Guide_TR.pdf",
                "Öğrenme ve savunma rehberi",
                ctx,
                tables,
            )
    if not args.skip_presentation:
        pptx_out = docs / "Warehouse_Safety_Presentation_TR.pptx"
        pdf_out = docs / "Warehouse_Safety_Presentation_TR.pdf"
        build_presentation(docs / "Presentation_TR.json", pptx_out, ctx)
        export_pptx_to_pdf(pptx_out, pdf_out)
    print("Built presentation documents successfully." if args.presentation_only
          else "Built all Turkish submission documents successfully.")


if __name__ == "__main__":
    main()
