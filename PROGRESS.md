# Progress

## Completed and verified

- Inspected the main checkout, software and CPU. NVIDIA driver communication and PyTorch CUDA were unavailable.
- Created the project virtual environment with access to existing local packages after PyPI DNS failed. Verified the pretrained checkpoint against the official published SHA-256.
- Verified Roboflow v3 public metadata, attribution and CC BY 4.0. Identified a two-class CC BY 4.0 fallback and documented both export paths.
- Implemented image and annotation checks, dataset hashing, sample overlays, exact duplicate detection, perceptual similarity screening, and split review.
- Inspected the installed YOLO26n graph, dual branches, tensor shapes, parameter and module counts, loss names and profiling estimate.
- Implemented controlled training, pre-test selection, held-out evaluation and the image/video/webcam demo.
- Executed both one-epoch synthetic training configurations, validation selection and evaluation. These are software verification fixtures.
- Passed six automated checks. Verified a saved image, a 12-frame MP4, and SAFE/WARNING overlay logic. Fixture AP and per-class values reproduced across two runs.
- Added and unit-tested a COCO-to-YOLO importer for the public Hugging Face archives. Pinned all three source files and their hashes, and preserved the publisher split and attribution.
- Downloaded and checksum-verified all 421 source images and reviewed sample labels and cross-split similarities. Removed two confirmed toy views from train and validation and verified that the publisher's test split is byte-for-byte unchanged.
- Completed both 35-epoch real-data runs and selected B by validation mAP50–95 before testing. A resumed from its fifth checkpoint after execution interruption. Both models were evaluated on the 42 frozen test images.
- Verified the B image and video demo on real footage and a held-out still. The 84-frame clip renders both states and plays with GUI-enabled OpenCV.
- Prepared reproduction instructions, technical report, ten-slide presentation material and learning guide.

## Remaining

- A physical webcam and its camera-specific installation could not be verified because no capture device is exposed. The video demo used a configured polygon and the optional GUI-enabled OpenCV build.
- Create local commits once the original checkout's `.git` directory is writable. Git fails to create `.git/index.lock` in the current read-only mount. No remote changes were made.

## Üç seed çalışması

- Kuratörlü bölüm: 294 train, 83 validation, 42 test, toplam 419 görüntü ve 869 kutu. Önceki iki eğitim seed 42 olduğu için pilot olarak korunuyor.
- Yeni deneyler seed 0, 1 ve 2 ile eşleştirildi. Aynı kaynak ağırlıklar, veri özeti, 416 piksel girdi ve altı CPU thread kullanılıyor. 35 epoch'u tamamlamak için early stopping kapalı.
- NVIDIA sürücüsü ve PyTorch CUDA kullanılamıyor. Eğitim sıralı başlatıldı. Kesintiye uğrayan ikinci A0 sürecinin klasörü özgün A0 koşusuyla karıştırılmayacak.

- Model inspector was rerun with the audited class order, at 416 and 640 pixels. Verified 126 Conv2d, 24 configured blocks, 261 leaf modules, 455 total modules, 2,534,372 trainable parameters, and 2.518/6.030 GFLOPs for the unfused transfer graph.
- Verified all 84 publisher test files (42 images and 42 labels) match the curated test files byte for byte.
- Added validation-only F₂ selection, downstream held-out evaluation, summary and paired-difference plots, and validation operating-point linkage for the demo.
- Pilot B at 0.08 reduced test person FN from 19 to 18 and increased FP from 7 to 19 against the original 0.25 threshold. Pilot analysis and pilot demo are saved separately from the paired series.
- Pilot video and still were decoded successfully. The 84-frame 720×540 H.264 clip has 29 displayed SAFE frames and 55 WARNING frames. This is a rendered-state count on a clip without alert annotations.
- Generated and rendered the 19-page Turkish report, 25-page illustrated guide with 48 questions and full rehearsal, and 10-slide PDF and editable PPTX with speaker notes. These reflect the seed-42 pilot until the full paired series is evaluated. Turkish text extraction, word bounding boxes, page counts and speaker notes passed checks.
- Eight automated tests passed, including threshold matching and sample-SD regression coverage. The original benchmark JSON and checkpoints remain intact.
- The first execution session was terminated after the A0 epoch-21 checkpoint. An autonomous recovery resumed at epoch 22 without resetting any training hyperparameters. Resume can change the random stream and is recorded.
- Git override applied. No staging, commits, branch creation or push. `FINAL_GIT_COMMANDS.md` proposes nine local commits.
- A0 completed 35 epochs. Its locked-run validation mAP50–95 is 0.483870. It resumed after checkpoints at epochs 21 and 22. Training record and checkpoint SHA-256 are under `results/three_seed/seed0`. B0 began sequentially.
- B0 completed 35 uninterrupted epochs. Validation mAP50–95 is 0.539848. Seed 0's validation-only pair selection is B0. Seed 1 training started from the original pretrained checkpoint.
- A1 reached 35 epochs without resumption and measured validation mAP50–95 of 0.450857. B1 started. The machine is on battery with no CUDA device available. The interim evaluator is available if sustained power prevents completing seed 2.
- AC power became available during B1. The runner continued the full schedule. The test gate will stay closed until the six-run validation selection and person operating point are written.
- B1 completed 35 uninterrupted epochs. Validation mAP50–95 is 0.549336. Seed 1's validation-only pair selection is B1. A2 started sequentially. The first two pairs passed protocol, ordered epoch-count and checkpoint digest validation.
- A2 completed 35 uninterrupted epochs. Validation mAP50–95 is 0.466768. B2, the sixth and last training run, started from the same COCO checkpoint.
- B2 completed 35 uninterrupted epochs. Validation mAP50–95 is 0.515900. The launcher completed all training records before a shell exit error. Evaluation was started separately, and the current launcher passed a clean re-entry that skipped all six completed runs.
- Verified 210 epoch records, six checkpoint hashes and the shared curated dataset hash. Validation selected B1 (mAP50–95 0.549336). The validation threshold sweep selected person confidence 0.12 by F₂. The application keeps forklift confidence at 0.25.
- Evaluated all six checkpoints on the preserved 42-image test split. Test mAP50–95 averaged 0.460819 ± 0.008026 with augmentation OFF and 0.524996 ± 0.014677 with ON. Within-seed B−A differences were 0.042666, 0.062017 and 0.087849. All individual and paired metrics, error examples and figures are under `results/three_seed/test/`.
- For B1 on the test split, threshold 0.12 had 29 TP, 12 FP and 15 FN for person. At 0.25 it had 27 TP, 7 FP and 17 FN. The validation selection and policy files predate test evaluation.
- Rendered the final B1 demo on the external 84-frame clip and the source-held-out still. Checked geometry, status, class counts and visibility of both confidence labels. The video decodes at 720 × 540 and 12 FPS, with 55 WARNING and 29 SAFE frames. These counts describe the overlay output.
- Verified the final 20-page technical report, 25-page illustrated learning guide with 48 questions and a rehearsal script, and 10-slide PowerPoint and PDF. Checked Turkish extraction, text boundaries, figures, notes and video metadata. The nine automated tests and the synthetic verification pair passed.
- Final work remains on `main` in the working directory. No staging, commit, branch creation or push was performed.
