# Result locations

Generated artifacts are local to this workspace.

| Location | Contents |
| --- | --- |
| `architecture.json` | Measured graph, tensor shapes, layer counts, losses and GFLOPs |
| `audit/` | Original converted dataset audit |
| `audit_curated/` | Frozen dataset counts, review, annotation samples and reviewed manifest |
| `experiment/{A,B}/` | Resolved arguments, per-epoch logs and checkpoints |
| `experiment/{protocol,training,selection}.json` | Reproducibility metadata, training duration and validation selection |
| `experiment/test/metrics.json` | Precision, recall, F1, AP and latency for both experiments |
| `experiment/test/{A,B}/` | Loss curves, confusion matrices, predictions and error examples |
| `smoke_reproduction/` | Synthetic fixture train, validation, evaluation and demo outputs |

A fixture run exercises the software path on generated rectangles. Its scores, selection and latency apply to that fixture only. The real-data experiment uses the reviewed, curated Forklift Dataset v1.

## Demo source

The demo input is a silent seven-second excerpt starting 78 seconds into the U.S. Army forklift training clip, resized to 720 pixels wide and sampled at 12 FPS. It exercises video decoding and inference on external footage. The clip is separate from the benchmark, and no zone-level accuracy metric was measured. [Source and rights](https://commons.wikimedia.org/wiki/File:JFC-UA_Service_Members_Train_NGOs,_Liberians_on_Forklift_150110-A-YW926-001.webm)

```sh
mkdir -p results/demo
curl --fail --location -o results/demo/source.webm 'https://upload.wikimedia.org/wikipedia/commons/a/ae/JFC-UA_Service_Members_Train_NGOs%2C_Liberians_on_Forklift_150110-A-YW926-001.webm'
ffmpeg -ss 78 -i results/demo/source.webm -t 7 -an -vf 'fps=12,scale=720:-2' \
  -c:v libx264 -pix_fmt yuv420p results/demo/forklift_clip.mp4
ffmpeg -ss 4 -i results/demo/forklift_clip.mp4 -frames:v 1 results/demo/input.jpg
```

The still used by `scripts/render_demo.sh` is a curated test image. Recreate the local demo input after the dataset import:

```sh
cp data/forklift-curated/test/images/26AJCLLVBKTB_jpg.rf.8786181411b6b396915d3f07e2efdd34.jpg results/demo/held_out_input.jpg
```

## Paired series

- `experiment/` contains the original seed-42 pilot, including its own validation selection and held-out test measurements.
- `pilot_thresholds/` contains the pilot F₂ selection and two-threshold comparison. The real 84-frame clip and annotated test still are under `pilot_thresholds/demo/`.
- `three_seed/seed{0,1,2}/` contains 35-epoch training records, experiment arguments, local checkpoints and per-pair selection. The plain-text seed logs include interruptions.
- `three_seed/selection.json` freezes the final validation winner across all six runs.
- `three_seed/thresholds/operating_point.json` freezes the person threshold before testing. The CSV contains the full validation sweep. The test JSON contains just the two prespecified operating points.
- `three_seed/test/` contains six detailed run measurements, individual and paired CSVs, the sample-SD summary, PR plots, confusion matrices, loss and validation mAP curves and annotated examples. FP/FN examples and confusion use the original fixed confidence 0.25 for comparability.
- `three_seed/demo/` contains the annotated clip, annotated still, representative frame and media metadata. The clip and checkpoints remain local.

Sample images and detection overlays derived from Forklift Dataset v1 are attributed to **Mohamed Traore, Forklift Dataset v1 (raw-images), CC BY 4.0**. The derived previews add bounding boxes and text. [Source dataset](https://universe.roboflow.com/mohamed-traore-2ekkp/forklift-dsitv/dataset/1) · [License](https://creativecommons.org/licenses/by/4.0/)

If a runtime interruption prevents completion of seed 2 after both earlier pairs finish, `bash scripts/finalize_three_seed.sh --interim` evaluates only the two completed seed pairs. It writes selection, test comparison and demo to `results/three_seed/interim`. The main selection stays reserved for complete six-run analysis. The documents identify the interim edition on their covers and slides. A later full build replaces that edition from verified six-run results.
