# Dataset and pretrained checkpoint

## Primary data

**Warehouse Safety Dataset, capjamesg, Roboflow Universe, v3 Larger Production Model**, generated May 22, 2025. The version page lists CC BY 4.0, 392 images, train/valid/test counts of 274/79/39, EXIF auto-orientation and stretch resize to 640 × 640. It reports no export-time augmentation. The overview identifies the classes as forklift and person. Use the class order from the downloaded `data.yaml`. [Version 3](https://universe.roboflow.com/capjamesg/warehouse-safety-rhspm/dataset/3) · [Project attribution](https://universe.roboflow.com/capjamesg/warehouse-safety-rhspm) · [License](https://creativecommons.org/licenses/by/4.0/)

The original browser export failed. The documented Roboflow version-export API requires authentication. After network access was enabled, the API replied HTTP 401 and required an API key. This session has no configured key. No public copy of the specific v3 archive was verified. [Roboflow export API](https://docs.roboflow.com/developer/export-data)

## Selected alternative

**Forklift Dataset v1 (raw-images)**, Mohamed Traore, CC BY 4.0, distributed as public COCO ZIPs by keremberke on Hugging Face. The source lists **295 train, 84 validation and 42 test** images annotated for forklift and person. The photographs come from a forklift image collection. Camera viewpoints and collection conditions may differ from the original overhead factory footage. The ZIPs bypass the Roboflow export interface and require no credentials. Use all three original splits from the pinned revision. [Original dataset](https://universe.roboflow.com/mohamed-traore-2ekkp/forklift-dsitv/dataset/1) · [Pinned mirror archives and digests](https://huggingface.co/datasets/keremberke/forklift-object-detection/commit/2c0f4e8e9085f3079b80137e780aab0e54936cfc) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

```sh
python -m scripts.import_forklift
python -m scripts.curate_forklift
python -m scripts.audit data/forklift-curated --out results/audit_curated
```

The importer validates each ZIP against its published SHA-256, verifies image dimensions and decoding, maps class names to YOLO IDs, converts COCO boxes to normalized YOLO coordinates, and preserves split membership and attribution in `source.json`. It writes annotation counts by class for each split. The audit independently screens for invalid or duplicate labels, exact duplicates and similar images across splits. Review the annotated train/validation samples for missing objects, loose boxes and incorrect classes, and keep confirmed related images in one split before training. All three archives were downloaded and verified. The raw conversion yielded 421 images with 458 forklift and 415 person boxes. Spot checks of the original labels found different camera angles, indoor and outdoor settings, partial boxes on seated or occluded people, and a toy forklift and figurine labeled as real objects. The two confirmed toy views straddled train and validation. Curation removed only those two photographs and their labels, documented by exact filename in [the curation script](../scripts/curate_forklift.py). The publisher's test images and labels are retained byte for byte.

| Curated split | Images | Forklift boxes | Person boxes |
| --- | ---: | ---: | ---: |
| Train | 294 | 318 | 295 |
| Validation | 83 | 95 | 74 |
| Test | 42 | 43 | 44 |
| Total | 419 | 456 | 413 |

The curated audit found one training image with an empty label file. It found zero decode errors, invalid or repeated boxes, pixel duplicates, or cross-split pHash candidates within distance eight. A supplemental review compared ordinary and horizontally mirrored fingerprints and inspected the 16 nearest pairs, which uncovered the two toy views at distance 16. No original filename stem appeared in multiple splits. This cannot establish recording-level disjointness without source-group identifiers.

## Weights

```sh
curl --fail --location -o data/yolo26n.pt https://huggingface.co/Ultralytics/YOLO26/resolve/main/yolo26n.pt
sha256sum data/yolo26n.pt
```

Expected SHA-256 is `9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef`. The local COCO checkpoint matched this published hash. [Ultralytics weight file](https://huggingface.co/Ultralytics/YOLO26/blob/main/yolo26n.pt)
