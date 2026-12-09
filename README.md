# Warehouse Safety AI

An undergraduate deep learning term project (**İstanbul Medeniyet Üniversitesi · Department of Computer Engineering · Deep Learning Course**) for detecting people and forklifts in fixed-camera footage. YOLO26n predicts boxes and class confidence. OpenCV displays WARNING when a detected person's bounding-box bottom center lies inside or on a camera-specific danger zone. The overlay shows both classes, their confidence values and per-frame counts, and inference FPS.

**Project Team**
- **Sümeyye Aslan (26120205088):**
  - Dataset ve Preprocessing
  - YOLO26n Model Mimarisi
  - Transfer Learning ve Eğitim
- **Enes Satıcı (24120205022):**
  - Augmentation ve Deney Analizi
  - Performans Değerlendirmesi
  - Danger Zone Algoritması ve Demo

**Research prototype.** Missed detections and localization errors can cause a false SAFE indication. The application has no safety certification.

## Environment

From the repository root, use Python 3.10 or newer. Rebuilding the PDFs and slides requires DejaVu Sans (bundled with Matplotlib), ReportLab, `python-pptx`, PyMuPDF (or Poppler `pdfinfo`/`pdftotext`), and LibreOffice or Microsoft PowerPoint for PPTX-to-PDF export; rebuilding the demo clip requires FFmpeg.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export YOLO_CONFIG_DIR="$PWD/.venv/ultralytics"
export MPLCONFIGDIR="$PWD/.venv/matplotlib"
python -m unittest discover -s tests -v
```

The recorded environment used PyTorch 2.9.1+cu128, Ultralytics 8.4.215, OpenCV 4.13.0 from the headless wheel, and six CPU threads on an Intel Core i5-13500H. The requirements provide GUI-enabled OpenCV for local playback. Use one OpenCV distribution in a clean environment.

## Data and training

The curated Forklift Dataset v1 has 419 images and 869 boxes. The 42 publisher test images and 42 test label files are byte-identical to the original split. The pinned import, license, exact toy exclusions and annotation counts are documented in [data/README.md](data/README.md). If the weights and dataset are already present, use the saved copies.

```sh
curl --fail --location -o data/yolo26n.pt https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26n.pt
python -m scripts.import_forklift
python -m scripts.curate_forklift
python -m scripts.audit data/forklift-curated --out results/audit_curated
```

Review the annotated samples, split audit and provenance. After confirming the recorded data fingerprint `81436cb1b94469856f7053450ed71b9e77fe30c80ade3c5c09190e21a9d071a8`, write the approved manifest and start the series:

```sh
python -m scripts.audit data/forklift-curated --out results/audit_curated --reviewed
bash scripts/run_three_seed.sh
bash scripts/finalize_three_seed.sh
```

A0/A1/A2 disable optional augmentation. B0/B1/B2 use HSV jitter, translation, scale, horizontal flip and four-image mosaic. Each pair shares one seed, the same COCO pretrained checkpoint, architecture and split. The schedule is 35 epochs at 416 pixels with batch size 8, SGD, FP32 and early stopping disabled. One process trains at a time. Rerunning the launcher skips recorded complete runs and restores a usable checkpoint for partial runs. The resume operation may change the random stream. Checkpoints and raw archival data stay local, so keep the existing workspace for resumption. Stored run manifests contain local absolute paths. A fresh checkout produces a fresh manifest for its own location.

The original seed-42 pilot remains under `results/experiment`. A synthetic smoke run exercises the pipeline without affecting the research data:

```sh
SMOKE_DIR=$(mktemp -d)
python -m scripts.train --smoke --out "$SMOKE_DIR/pair"
python -m scripts.evaluate "$SMOKE_DIR/pair" --allow-fixture
```

## Evaluation and model selection

All six 35-epoch runs completed. B1 won by validation mAP50–95 (0.5493). On test, augmentation ON achieved mAP50–95 of 0.5250 ± 0.0147 across the three seeds, compared with 0.4608 ± 0.0080 for OFF. The paired difference was +0.0642 ± 0.0227. B1's validation-selected person threshold was 0.12. Against the original 0.25 threshold on test, this found two additional person boxes and produced five additional false positives.

The finalizer verifies the dataset and checkpoint digests, resolved arguments and 35 epoch records per run. It selects the checkpoint with highest validation mAP50–95. A validation sweep over 0.05–0.90 in increments of 0.01 maximizes person F₂. Ties favor greater recall and then the higher threshold. The checkpoint and operating point are written before testing. The finalizer compares the original 0.25 and selected person thresholds on the unchanged test split. Forklift retains 0.25. Box matching is class-aware and score-ordered at IoU ≥ 0.50.

The six-run outputs contain individual metrics, group mean ± sample SD, and ON − OFF differences within each seed. Those estimates are descriptive. Test images were used by the original seed-42 pilot and play no role in the new model or threshold selection. See [results/README.md](results/README.md) for artifact locations, timing scope and video reconstruction.

## Run the demo

After the six-run finalizer completes, reconstruct the local clip and still if needed using [results/README.md](results/README.md). Then run:

```sh
source .venv/bin/activate
export YOLO_CONFIG_DIR="$PWD/.venv/ultralytics"
WINNER=$(python -c 'import json; print("results/three_seed/" + json.load(open("results/three_seed/selection.json"))["checkpoint"])')
POINT=results/three_seed/thresholds/operating_point.json
python -m src.demo --weights "$WINNER" --operating-point "$POINT" \
  --source results/demo/forklift_clip.mp4 --zone configs/zone_forklift_clip.json
python -m src.demo --weights "$WINNER" --operating-point "$POINT" \
  --source results/demo/held_out_input.jpg --headless --output results/three_seed/demo/held_out.jpg
bash scripts/render_demo.sh
```

Press **Q** or **Esc** to end live playback. To process another configured camera, pass a video or camera device such as `--source 0` and its own `--zone`. List normalized polygon vertices in boundary order, using the upper-left corner as the origin. A physical webcam was unavailable for verification. The saved image and video exercise the normal OpenCV decoding and inference path.

The seed-42 pilot also has an independently rendered video and its own validation-selected threshold. Its render command is:

```sh
bash scripts/render_demo.sh results/experiment/selection.json \
  results/pilot_thresholds/operating_point.json results/pilot_thresholds/demo
```

## Turkish submission material

- [Technical report PDF](docs/Warehouse_Safety_Technical_Report_TR.pdf) (20 pages)
- [Illustrated learning guide PDF](docs/Warehouse_Safety_Learning_Guide_TR.pdf) (25 pages, 48 defense Q&A and 10-slide rehearsal)
- [Editable ten-slide PowerPoint with speaker notes](docs/Warehouse_Safety_Presentation_TR.pptx)
- [Presentation PDF](docs/Warehouse_Safety_Presentation_TR.pdf) (10 slides)

Editable sources are [docs/Technical_Report_TR.txt](docs/Technical_Report_TR.txt), [docs/Learning_Guide_TR.txt](docs/Learning_Guide_TR.txt), and [docs/Presentation_TR.json](docs/Presentation_TR.json). Explanatory diagrams are generated into `docs/figures/` via `python -m scripts.document_figures`. `python -m scripts.build_documents` regenerates the PDFs and slides directly from the measured JSON results under `results/` without retraining or altering experiment artifacts (its `--pilot` option builds the seed-42 pilot edition). `python -m scripts.verify_deliverables` verifies page counts, Turkish glyph extraction, unclipped word bounding boxes, student identity fields, speaker notes ($\ge 80$ chars per slide), and the rendered 84-frame demo video, writing the QA manifest to [docs/deliverable_qa.json](docs/deliverable_qa.json). AI assisted implementation, verification and document drafting.

[PROGRESS.md](PROGRESS.md) records verified milestones. [docs/LICENSING.md](docs/LICENSING.md) lists data (CC BY 4.0), model (Ultralytics AGPL-3.0) and demo media (U.S. Army public domain) attribution.
