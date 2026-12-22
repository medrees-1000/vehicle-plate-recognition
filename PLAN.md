# PLAN

Single planning file. Decisions below were agreed in the planning interview. Anything marked "verify" is not yet checked.

## Goal
- ALPR for US/EU plates: YOLO plate detector + OCR. Image-only.
- Only detection is trained. OCR is pretrained and evaluated, not trained.
- Main goal (not gated): a detector trained on CCPD (stage 1), then fine-tuned on a US/EU-weighted mix (stage 2), beats a pretrained plate-detector baseline on a held-out US/EU test set. Results are reported honestly either way.
- Domain gap: CCPD is Chinese plates only (blue, province character). It teaches "what a plate looks like" and detection under tilt/weather/blur. It gives no usable Latin OCR labels. Stage 2 closes the gap; an ablation (US/EU only) measures what CCPD adds.
- Bonus (secondary): a few hundred held-out CCPD images, reading accuracy reported separately with PaddleOCR's Chinese model, no extra training.
- Pretrained weights everywhere: COCO YOLO nano (small only if nano misses by a clear margin), pretrained PaddleOCR, a pretrained plate-detector baseline.
- Deployment in mind (Hugging Face Space, Gradio, CPU-only, ONNX): drives the nano choice. Not planned in detail.

## Datasets & licenses
Licenses rule: for every dataset record the source URL, version, checksum and the license as shown on its page, before use. Images and archives are never committed or redistributed (`data/` stays git-ignored). Which weights to publish is decided at deploy time, and the README lists the data sources and their licenses. Rows marked "verify" are open.

| Dataset | Role | License as shown | Source / checksum |
|---|---|---|---|
| CCPD2019 subset | Stage 1 train + 300 held-out Chinese test | Zenodo record: CC BY 4.0. Original repo (github.com/detectRecog/CCPD) terms not yet read (verify). Committed notebooks: stats and plots only, no sample images | Zenodo 15647076, CCPD2019.tar.xz, 13.2 GB, MD5 0dfbca0e6fcb7cb8ea720b0eae94c735; archive has 9 subfolders, 355,013 jpgs: base 199,996, challenge 50,003, tilt 30,216, fn 20,967, blur 20,611, db 10,132, rotate 10,053, weather 9,999, np 3,036 (no plates, excluded) |
| UC3M-LP | Spain (EU) evaluation set, zero-shot: all 1,975 images, with the authors' 395-image test split reported separately. An optional EU-adapted model may train on the authors' train split only, decided after the zero-shot numbers (see the Evaluation rules). Never shared, no shared converted copies | Zenodo record page (read 2026-11-14): Creative Commons Attribution 4.0 International, v1, published 2024-02-01. The paper record (CC BY-NC-ND) and GitHub (ODbL) claims were not read in M1b-6; the conflict stays open and no choice is made. Training on it adds a licence risk for any published weights; published weights are chosen at deploy time. The authors blur some random plate characters and alter vehicle colour for GDPR, so OCR scores on it are not absolute. Labels: one JSON per image with plate polygons, no vehicle box; `lp_id` = two-letter prefix + hyphen + plate text with exactly 2 `*` per plate (the `*` is inferred to mark masked characters; the dataset page does not say so) | Zenodo 17152029, UC3M-LP.zip, 4.5 GB, MD5 496e3b5e66b78d231f71d85c0e5e11a3 (checked; download 765.8 s); 1,975 images (train 1,580 / test 395, the authors' split), 2,547 plates (train 2,056 / test 491), no README. Converted in M1b-6 to `MyDrive/alpr/archives/uc3m_yolo.tar` MD5 e3ef306731f33095bac983338c6adb04, `uc3m_labels.csv` MD5 deccc9443b71c73fe247666d8466527a (contains partial plate text: Drive only, never printed or committed) and `uc3m_yolo.dropped.csv` MD5 ee708d592da4e47ebd302ae7e0dd221b (empty); code src/alpr/uc3m.py |
| Roboflow License Plates, 350 images, v5 (train folder augmented x4; valid and test unaltered) | US pool: train folder (979 images). valid + test (70 + 35 = 105 images, unaltered) = the US test set (it contains plates from several regions, see M1b-5), never used for tuning (M1b-4, decided 2026-11-13). Boxes only; plate class kept, vehicle class dropped | Open Images subset. Annotations CC BY 4.0, images CC BY 2.0 (recorded as shown, not verified) | public.roboflow.com/object-detection/license-plates-us-eu; M1b-3 confirms which page the zip came from (samrat-sahoo appears to be a fork); zip `License Plates.v5-augmented-license-plates.yolov8.zip` MD5 13e58f5a41f8e2e79375e9944c66dd4d (notebooks/03_roboflow_audit.ipynb, Step 0; VM copy matched the Drive copy) |
| Objects In The Wild, 462 images, v6 | US pool: whole set, all splits (1,110 images, train folder augmented x3; M1b-4). Plate-only boxes, no text. Some images blurry | CC BY 4.0 as shown (recorded as shown, not verified); images from Google images and Central Florida parks; the README has a takedown clause | https://universe.roboflow.com/objects-in-the-wild/license-plate-recognition-lhqow ; zip `License Plate Recognition.v6i.yolov8.zip` MD5 5970cdf35e4dbe188f2c82de92536ecb (notebooks/03_roboflow_audit.ipynb, Step 0; VM copy matched the Drive copy) |
| license-plate-usa, 670 images, v1 | US pool: whole set, all splits (1,874 images, train folder augmented x3; M1b-4). Plate-only boxes, no text; about half the labels are polygons, converted to bounding rectangles | CC BY 4.0 as shown (recorded as shown, not verified); no image source stated | https://universe.roboflow.com/custom-dataset/license-plate-usa ; zip `License-plate-usa.v1i.yolov8.zip` MD5 47ab70118bd47344bacba2c1efe4101a (notebooks/03_roboflow_audit.ipynb, Step 0; VM copy matched the Drive copy) |
| Roboflow EU candidates (e.g. patrick-neicu/european-license-plates, sumit-sharma-kcdlk/eu-license-plate-detection) | Candidates for stage 2 training | pending license check; ELP is academic-only and its country is unclear, so it needs checking. Paid sets (UniData, Appen) not used. Kaggle UniData unverified, not used | chosen at M1b-3 |
| OpenALPR benchmark | Candidate, check in M1b-3 (US/EU images, verify annotations and license as shown). Repo is AGPL-3.0 but image license is unstated | verify | github.com/openalpr/benchmarks |
| Pretrained baseline detector | Baseline to beat. Candidate A only (2026-11-15, model card read): Babblu2821/alpr-plate-detector (YOLOv8s, 640, `best.pt` 22.5 MB), scored once on the test sets, no validation comparison. B (yasirfaizahmed/license-plate-object-detection, YOLOv8n, 640, `best.pt` 6.24 MB) is a fallback only if A cannot be scored; it was not chosen because its page flags a pickle scan (23 imports), it reports no metrics and its dataset source is unverified | A: weights licence MIT (HF tag), trained on Roboflow "European License Plates" (1,455) + "Indian License Plate (NIVU)" (1,650), both CC BY 4.0 as shown on the card. B (fallback): Apache-2.0 (HF tag), trained on keremberke/license-plate-object-detection "full" (source and licence not described). Neither lists CCPD or our Roboflow sets; whether they saw our test images is not verifiable. Licences are the cards' own claims, not checked against the datasets | https://huggingface.co/Babblu2821/alpr-plate-detector ; https://huggingface.co/yasirfaizahmed/license-plate-object-detection ; HF commit 4ae32c182f083f1a60c3a8c1a19ad82b2674eea3, `best.pt` MD5 4e15fe9c09df4c3bd0e91c02c3ff18bf, 22.52 MB (downloaded in a fresh runtime before Drive was mounted; copy on Drive at `MyDrive/alpr/weights/baseline_A_best.pt`, never in the repo); licence tag on the card: mit (the uploader's claim, not verified); one class `license_plate`, task detect, 11,125,971 parameters, 28.4 GFLOPs |

Rules:
- Test sets are held-out sources, except samrat_v5, whose valid + test is the US test while its train folder trains; allowed because the audit found no cross-split near-duplicates. CCPD is split by plate, not by image: all photos of one plate stay on the same side (train, validation or test).
- Near-duplicate check before freezing: dHash (Pillow), Hamming distance <= 6, between every training source and every test set, and among the three Roboflow sets (the Objects In The Wild author says some photos came from another dataset).
- Augmented copies are allowed in train. All copies of one source photo, plus any ORB-linked twins, stay on one side. Test and validation must contain no copy of a training photo.
- Labels for plate text are "AI-proposed, human-verified": Claude Code reads copied crops and proposes text, the author checks every one against its crop. PaddleOCR, EasyOCR and fast-plate-ocr are never used to make labels, because they are the models being tested. The crops are read by Claude Code (an AI service).
- Baseline: prefer documented training data, do not reject undocumented ones. If the baseline saw test images, that can only inflate its score (the comparison is then conservative); say so in the README.
- Downloads > 1 GB need user approval first. All raw archives and zips (including the Roboflow zips and UC3M-LP) are kept once in `MyDrive/alpr/archives`, a private folder that is not shared, with MD5 checked.
- CCPD2019 subfolders overlap: 34,917 basenames occur in more than one subfolder (76,412 of 355,013 files, 21.5%), only outside ccpd_base and ccpd_np. Share of each subfolder's files in a duplicated name: blur 72%, db 67%, fn 67%, rotate 61%, challenge 48%, tilt 35%, weather 1%. Names encode the annotation, so these are very likely the same image (not verified byte-for-byte). Rule: deduplicate by basename before sampling (ccpd_np excluded first); each unique image keeps one subset label by fixed priority, rarest first: weather, rotate, db, blur, fn, tilt, challenge (base last). The subset label is only a sampling stratum; analysis and error slices use measured or derived quantities (box geometry from bbox/vertices, filename brightness; see the EDA findings for fields not to use), not the subset label.
- CCPD overlap findings (notebooks/01_eda.ipynb, 5a): 313,518 unique names (310,482 excluding ccpd_np). A name appears in 1 to 6 subfolders (1: 278,601; 2: 28,989; 3: 5,384; 4: 454; 5: 74; 6: 16). ccpd_base overlaps with nothing; largest pairwise overlaps: blur-challenge 12,694, challenge-fn 7,919, fn-tilt 4,808. Available per subset label after dedup: weather 9,999, rotate 10,050, db 9,901, blur 16,629, fn 16,718, tilt 21,353, challenge 25,836, base 199,996. The hard subfolders (blur, challenge, db, fn, rotate, tilt, weather) are overlapping tags, not disjoint classes.
- CCPD sample (built in M1a, seed 0): 17,900 images = 17,600 train + 300 held-out, packed as one `ccpd_sample.tar` (1.26 GB; `train/`, `heldout/`, `manifest.csv`), MD5 5019a5333b4a92aded34cd3fb52eff4c, checked after the build and again after the copy to `MyDrive/alpr/archives/` (manifest `ccpd_manifest.csv` beside it).
- CCPD EDA findings (notebooks/01_eda.ipynb, M1a; counts only):
  - Images and boxes: all 17,900 images open; one image size, 720x1160. Plate box median 225x111 px (3.1% of the image), centred at cx 0.50, cy 0.45; aspect ratio has two modes (about 1.3 and 2.7).
  - Filename fields are not comparable across subfolders. In the 7 non-base labels the area field is about the measured plate fraction x 10,000 (median ratio 9,973-9,991 per label). In ccpd_base 98% of rows have area > 1e6 (median ratio about 7.6e12) and the tilt_h median is 90 vs 2-22 elsewhere. Rule: do not use the area or tilt fields across labels; derive geometry (plate area fraction, aspect, skew) from bbox/vertices.
  - Brightness and blur: filename brightness matches the measured plate brightness (Spearman 0.98 overall, 0.89-0.99 per label). Filename blur only partly (0.65 overall; per label from -0.14 in fn to 0.84 in db): do not use blur for slicing, notably in fn.
  - Label sanity: all 17,900 images usable; a box vs vertices gap above 10% of the longer box side occurs only in 47 ccpd_base images.
  - Plates: 17,311 distinct plates in 17,900 images, up to 5 images per plate. 16 of the 300 held-out images share a plate with a training image (vehicle-level leakage); open decision for M1b.
  - Domain: 16,038 of 17,900 plates (89.6%) start with the Anhui character and 15,391 (86.0%) have A as the second character, so the sample is regionally very narrow, which supports the US/EU stage 2.
  - Duplicates inside the sample: 8 exact duplicate files in 4 groups (none across train and held-out); dHash Hamming <= 6: 162 pairs, 131 images (0.7%); 5 of the 300 held-out images have a near-duplicate in train.
  - Re-split (M1b-1, `python -m alpr.ccpd split`, seed 0, manifest `MyDrive/alpr/archives/ccpd_split.csv`: member, subset, split, plate, bundle, box_gap): images are bundled if they share a plate or have dHash Hamming <= 6 (chains join); whole bundles are assigned. Counts: train 16,600 / validation 1,000 / held-out 300 = 17,900; per label 2,075 / 125 / 37-38 (held-out 38 for base, blur, challenge, db). 47 box_gap images (all base), none in held-out. Bundles larger than 20 images go wholly to train; only one is that large (47 images). The next largest has 10 images, then 5. No validation or held-out image shares a plate or a dHash link with a train image.
  - YOLO conversion (M1b-2, `python -m alpr.ccpd yolo`, checked in notebooks/02_ccpd_yolo_check.ipynb): `ccpd_yolo.tar` in `MyDrive/alpr/archives/`, MD5 bd44986acd6691a4f90fbea1e6017682 (VM copy matches the Drive file). Layout `images/{train,val,heldout}/`, `labels/{...}/` (one line `0 cx cy w h` from the filename box, normalised), `data.yaml` (train images/train, val images/val, test images/heldout, `names: {0: plate}`, no `path:` key). Of 17,900 images in the split file, 17,853 kept and 47 dropped (all box_gap, all ccpd_base: 44 train, 3 val; none in held-out); no other drop reason occurred. Kept per split: train 16,556 / val 997 / heldout 300. Per label: ccpd_base 2,031 / 122 / 38; the other seven labels unchanged (train 2,075, val 125, held-out 37-38). Extracted image and label counts match the expected counts in every split; 0 malformed label files. Visual check: boxes sit on the plates in train and held-out samples; smallest boxes 0.22-0.25% of the image, largest 29-32%. The dropped list is `ccpd_yolo.dropped.csv` beside the tar.
  - dHash finding: the 47-image bundle has 47 different plates, 0 same-plate pairs and 105 dHash-only pairs across 6 subfolders. Whole-image dHash at <= 6 therefore links look-alike scenes of different cars, not only copies. M1b-7 must look at the flagged pairs before treating them as duplicates.
  - Sample vs population: within each label the sample matches the population (medians agree); across labels it does not: the sampled fraction runs from 22.6% (db) to 1.1% (base), so the 300 held-out is also stratified by label. Chinese reading accuracy must be reported per label.

## Evaluation
- Detection: mAP@0.5 and mAP@0.5:0.95 on the US/EU test set.
- Detectors compared: (1) baseline = an existing public plate detector, untouched, named in M2, (2) CCPD only, (3) US/EU only (ablation), (4) CCPD then US/EU (main).
- OCR engines are tested, never trained. Pick the OCR on the human-verified US crops, pick the detector by mAP, then run the best of each end to end. No grid of all pairings.
- Reading: exact match (case-insensitive, ignoring spaces, hyphens, dots, middle dots, colons and accents) is the headline; also character error rate and CPU latency per plate.
- Crops: ground-truth boxes (isolates OCR) and detector boxes (end-to-end). End-to-end uses one fixed OCR engine across detectors.
- Reported separately: Spain (EU), US, Chinese held-out (per CCPD subset label, since the 300 are stratified by label).
- Test sets are never used for tuning or model selection. Validation slices are held out from each training source.
- Target size: at least 300 text-labelled US/EU plates in total (about 150-300 US plus UC3M-LP). The real count is reported. US so far (M1b-5): 65 confirmed plates, 86 with the guess labels.
- US OCR scoring rule (M1b-5): the main score uses confirmed plates only (final status readable). A second number adds the guess plates. Partial plates are also reported separately. Unreadable and not_plate rows are not scored. The scoring text is `corrected_text` when present, otherwise `proposed_text`; the scoring status is `final_status`.
- UC3M-LP rules (pre-declared 2026-11-14, before any score):
  - (a) Zero-shot evaluation on all 1,975 images via `data_all.yaml`, with the authors' 395-image test split reported separately.
  - (b) An optional EU-adapted model is decided only after the zero-shot numbers. It trains only on the authors' train split with a validation slice taken from it, and is evaluated only on the 395, which are never used for tuning.
  - (c) Spanish OCR is scored by wildcard match on the text after the prefix (a prediction fits if each `*` accepts any single character), not by exact match. This is not comparable with the US exact match. The prefix is not part of the scored text.
  - (c, revised 2026-12-16, before any EasyOCR or PaddleOCR UC3M score; see the decision log) a prediction is correct if it passes the wildcard match above OR equals the label text with every `*` removed (`metrics.uc3m_match`). The wildcard-only result is kept as a labelled secondary.

- Reader preprocessing (M2-2b; professor's feedback, 2026-12-16):
  - Methods: CLAHE, sharpening, perspective correction. The three engines are each scored on the same crops; the `none` variant is the control. Declared 2026-12-17, before any preprocessed score.
  - Settings (fixed; not tuned on the UC3M test, the US crops or any other test set; any tuning would use a validation slice declared first):
    - CLAHE: OpenCV, clip limit 2.0, 8x8 tiles, applied to the L channel (Lab).
    - Sharpening: unsharp mask, Gaussian sigma 1.0, amount 1.0.
    - Perspective correction (UC3M only): warp the 4 labelled polygon corners to an upright rectangle sized from the polygon's edge lengths, no resizing. 5- and 6-point polygons, and degenerate 4-point polygons (an edge under 1 px or an area under 1 px2), fall back to the `tight` crop (polygon bounding rectangle, no margin, no warp; changed 2026-12-17 before any preprocessed score, see the decision log), so every perspective crop is a no-margin crop; the number of plates per reason (`warped`, `not_4_points`, `degenerate`) is reported.
    - Order when combined: perspective, then CLAHE, then sharpening.
  - Variants (names as in the notebooks). US (4): `none`, `clahe`, `sharpen`, `both` (CLAHE then sharpening). UC3M (8): those four plus `tight`, `tight+both`, `perspective`, `perspective+both` (perspective, CLAHE, sharpening). Every variant is reported.
    - `none` is the ordinary crop (polygon bounding rectangle plus a 10% margin per side, `uslabels.crop_box`). `tight` is the polygon's bounding rectangle with no margin and no warp (`preprocess.tight_box`: floor of the minima, ceil of the maxima, clipped to the image; any number of points). `tight+both` is `tight`, then CLAHE, then sharpening.
    - `perspective` has no margin (declared above), so it differs from `none` in margin as well as in warp. **`perspective` vs `tight`, and `perspective+both` vs `tight+both`, isolate the warp; `none` vs `tight` shows the margin.** Plates that fall back use the tight crop, so for them `perspective` equals `tight` exactly and the two pairs differ only on the warped plates; the counts per reason are reported.
  - Sets: US, the 129 crops, for every variant except those with perspective (not run on US); UC3M, the authors' test split (491 plates), 8 variants.
  - Perspective correction uses the label polygon (`poly_coord`). That uses ground truth, so it measures what a perfect corner finder would give, not a deployable pipeline. The report says so.
  - Scoring: US as declared (exact match, CER); UC3M by the revised rule (c), the same for all variants; per engine.
- Detector resolution (M2-3): imgsz 640 (control), 960, 1280 on UC3M only. The US sets were exported at 416 px (samrat_v5, florida_v6) and 640 px (usa_v1), so running the US test above its export size cannot add detail; it is not tested there. CCPD images are 720x1160 and are not part of this test. Same `model.val` settings as M2-1.
- Model size (M3-1), hyperparameter sweep (M4-1): chosen on validation sets only; the test sets are scored once per final model.
- Pipeline evaluation (M5-1): one fixed reader across detectors (see Crops); latency as in the M2 latency rule.

## Known limits (for the report)
- Perspective correction (M2-2b): corner ordering is by geometry (top-left = smallest x+y, bottom-right = largest x+y, and so on) and can fail for plate tilts near 45 degrees or more. 4-point polygons with an edge under 1 px or an area under 1 px2 fall back to the tight crop and are counted apart from the 5- and 6-point fallbacks.
- Stage 2 training data is small; its real count is reported.
- The EU test covers one country (Spain).
- The US test mixes image quality, and OCR excludes unreadable plates, so its score leans toward easier images. It also mixes regions (seen while labelling: US, UK, German, Australian, Dubai and Thai plates), so it is not a US-only test.
- US plate text is AI-proposed, human-verified. Claude Code proposed text for 85 of the 129 plates; the author's `corrected_text` changes cover 6 plates (2 fixes of a proposed text, 4 partial plates I had marked unreadable); 40 plates are final unreadable (by reason in M1b-5). These counts cover text only: changes of status (for example to unreadable, mirrored or not_plate) are not counted as corrections.
- CCPD results are reported per label (about 37 held-out images each, noisy).
- CCPD boxes are upright rectangles around 4 marked corners, so large tilted plates have loose boxes with empty corners; this may lower mAP@0.5:0.95 (strict IoU) on them.
- All three Roboflow exports are stretched to squares (416 px for samrat_v5 and florida_v6, 640 px for usa_v1), so plate aspect ratio is distorted.
- Plates are small: median plate width about 50 to 65 px (samrat_v5, florida_v6, at 416) and about 80 to 100 px (usa_v1, at 640), versus about 225 px in CCPD. OCR crops will be hard.
- usa_v1 valid and test have only 34 images each and are video frames (an "fps" overlay). About half its labels are polygons, not boxes; they would need converting to bounding rectangles.
- samrat_v5 has a second class (vehicle); only the plate class would be kept.
- The Step 7 "unaltered_looking" column in notebooks/03_roboflow_audit.ipynb is unreliable for usa_v1 and samrat_v5, because the black-border score also fires on natural black bars.
- The usa_v1 ORB threshold of 40 has not been checked on the lowest-scoring pairs.
- US set (M1b-4): no image was reviewed by hand; the leak check is automatic, so a copy that ORB and dHash both miss could remain. ORB recall at 42 was 0.93 on synthetic copies (audit).
- usa_v1 copies are not grouped by name: a usa_v1 copy is removed only if it matches a test or validation image itself.
- The name-copy cap leaves the 520-image Florida group in train (the florida_v6 name group has 525 images). It probably holds near-duplicate frames (unverified) and could hold copies of validation images that ORB missed.
- A chance match at score 49 (cross-set, T = 42) shows that T = 42 still gives some false removals (cost: a few training images).
- Tiny boxes (area share below 0.0005): samrat_v5 113 of 1,326, florida_v6 294 of 1,494, usa_v1 6 of 1,612. Boxes above 0.5: samrat_v5 0, florida_v6 8, usa_v1 2. Median area share 0.0098, max 0.8969 (4,432 boxes, all splits).
- The US test is 105 images from one source (samrat_v5) with 129 plates; plates from several regions were seen while labelling (not counted per region). Of the 129, 65 are confirmed labels (the main OCR score is on these).
- US labels (M1b-5): the 21 guess labels are unconfirmed readings of blurry plates. 19 plates were too small to read and are excluded, so the OCR test favours larger, clearer plates. The 4 partial plates show only part of the plate. The labels come from an AI reading checked by the author against the sheets, not from a second independent human reader. The leak check flags 3 known numeric coincidences (a table row in notebooks/03_roboflow_audit.ipynb, also in its history, and a package hash in uv.lock), reviewed by hand and not plate text.
- Validation is small: 92 images, 12 from Florida. The model-size choice (M3-1) and the sweep (M4-1) use it, so US-side differences are noisy.
- Reader preprocessing with the label polygon is an upper bound on perspective correction, not a deployable result (M2-2b).
- A higher detector resolution can only help where the source image has more pixels: UC3M images are up to 9,248 px, the US sets are 416/640 px (M2-3).
- UC3M-LP: every plate has 2 masked characters (inferred from the `*` in `lp_id`); the authors altered vehicle colours and blurred characters for GDPR.
- UC3M-LP plates are small relative to the images (median box 0.33% of the image area, 209 of 2,547 under 0.05%; images up to 9,248 px per side), so evaluating at imgsz 640 may miss many; a larger evaluation size is to be tried at M2 (not measured).
- UC3M-LP has 9 distinct `lp_id` prefixes (AD 2,155; AN 343; BD 18; BN 13; DD 8; EN 3; DN 3; ED 3; CD 1); their meaning is unknown (not read).
- UC3M-LP: the authors' train and test contain the same vehicles (M1b-7: 86 of the 395 test images share a plate with 127 train images). The 1,975 images therefore contain repeated vehicles, and the effective number of independent test vehicles is smaller than 1,975.
- Leak check scope (M1b-7, 2026-11-14): UC3M-LP vs CCPD train, UC3M-LP vs the US train/validation pool, CCPD held-out vs the US pool and UC3M-LP train, US test vs UC3M-LP train, and CCPD held-out vs CCPD train were checked by MD5 and dHash only, not ORB (ORB on about 40 M pairs is about 44 h on CPU by the audit's per-pair rate; check 4 alone 5.5 to 12.4 h). Altered copies between these sources are therefore not checked, and the sources are assumed unrelated.
- Leak check, ORB limits (M1b-7): the control for check 3 is cross-domain, so chance matches inside UC3M-LP may be more frequent than the estimate (T3 = 60 was chosen from it after the results were seen); the positive control used mild alterations (rotation, crop, noise) applied after resizing; there is no positive control for check 1, and its ORB was not run; check 4 has no copy-free same-domain control.

## Presentation notes (15 Nov)
- Data availability: no clearly licensed US plate set of useful size beyond the 350-image one, so stage 2 data is small.
- Licensing: every source's license as shown on its page is recorded; no images or archives are redistributed; the choice of published weights is made at deploy time.

## OCR
- Compare three engines on identical crops: PaddleOCR (primary), fast-plate-ocr, EasyOCR. Tesseract only if trivial.
- PaddleOCR: pretrained English/Latin recognizer for US/EU, Chinese model for the Chinese test.
- fast-plate-ocr: code MIT. Weights license unstated, regions of current models unstated (legacy global model: "+65 countries", unverified). Evaluate it; deploy only if the weight license is clarified (open an issue with the author). Mark "weights license unstated" here and in the README.
- Deployed engine: best exact match on US/EU with a CPU latency ceiling of 500 ms/plate.

## Colab/Drive
- Free T4, disconnects expected. Runtime is remote: nothing local is visible.
- Drive layout: `MyDrive/alpr/{archives,ckpt,runs}`. Raw archives and packed subsets are single `.tar` files.
- CCPD: stream-extract only the sampled subset, never the whole archive.
- Training always runs from the VM's local disk: copy the packed subset to `/content` first, never train from the Drive mount. MD5 check after copy.
- Notebooks mount Drive, clone the public repo, install without torch (preinstalled), then explore, train (Ultralytics API), evaluate and report. `src/alpr/` is only data plumbing plus small tested shared helpers. Data prep runs as repo commands (`python -m alpr.ccpd ...`).
- Checkpoints saved to Drive every epoch; after a disconnect the notebook resumes with `resume=True` from the latest `last.pt`. Stage 2 takes stage 1's `best.pt` from Drive.
- Parameters and seed (`seed=0`), `imgsz=640`, AMP on, all in a top cell. Notebooks are run with Restart & Run All before committing; executed outputs are kept.

## Repo structure
- `pyproject.toml` + `uv` + lockfile. `src/alpr/` installable package (data plumbing + shared helpers). `notebooks/` numbered, executed outputs kept. Tests in `tests/` with `tests/fixtures/` (<10 small images).
- Torch is NOT a dependency on Colab (preinstalled). PaddlePaddle lives in an optional extra (`ocr-paddle`).
- `requirements.txt` is deleted once everything is migrated (user approved).
- Public GitHub repo, code only. Weights and demo go to Hugging Face.
- One notebook per OCR engine (fast-plate-ocr, EasyOCR, PaddleOCR); no `ENGINE` switch in a shared notebook (decided 2026-11-15; notebook 09 becomes the fast-plate-ocr one, split not yet done).
- License: AGPL-3.0 (Ultralytics).
- This is the only planning file. No DATA.md, no `docs/`.
- Exact commands go in CLAUDE.md "Commands" after M0.

## Pipeline coverage
Status is updated as milestones finish. Verify column = how the claim is reproduced. Verification means running the numbered notebooks in order plus the data-prep commands, all listed in the README.

| Stage | Status | Reason | How to verify |
|---|---|---|---|
| EDA | done (M1a) | Know the subset before training: balance, sizes, label sanity | run `notebooks/01_eda.ipynb` (Restart & Run All): subset balance, image sizes, bbox sizes, brightness/blur/tilt, label sanity, duplicates (plots in the executed notebook, PNGs also on Drive); findings in the Datasets rules |
| Cleaning | partly done (M1a: unparseable names, cross-subfolder duplicates; sample check: 17,900 of 17,900 images usable, 8 exact-duplicate files, 47 base images with a box/vertices gap > 10%; US Roboflow, M1b-4: 87 images dropped as no plate, florida_v6 62 and usa_v1 25); rest M1b | CCPD filenames carry labels; corrupt images/bad boxes must not reach training; the same image appears in several subfolders (see Datasets rules) | sample command prints unparseable and collapsed-duplicate counts; cleaning script prints counts dropped per reason; pytest on fixtures; duplicate and label-sanity analysis in notebooks/01_eda.ipynb |
| Preprocessing | CCPD done (M1b-2); US Roboflow done (M1b-4); US OCR crops and text labels done (M1b-5); rest M1b | CCPD filename -> YOLO boxes; Ultralytics letterbox to 640 | conversion script + test; counts printed; box check in notebooks/02_ccpd_yolo_check.ipynb; US: tests/test_roboflow.py, box check in notebooks/04_us_split.ipynb |
| Feature engineering | skipped for the detector | CNN learns its own features; hand features would not be available at inference. The filename area and tilt fields are not comparable across subfolders (EDA), so analysis uses geometry derived from bbox/vertices (plate area fraction, aspect, skew) and filename brightness; blur is unreliable. Used for sampling and error analysis only, never as model input | sampling script prints strata counts (M1a); notebooks/01_eda.ipynb (5e, 5h) |
| Split | CCPD done (M1b-1); US Roboflow done (M1b-4); leak checks and test-set freeze done (M1b-7; UC3M-LP train exclusion list, used only for the optional EU adaptation) | US: one pool of 3,963 images, samrat_v5 valid + test (105) = US test, validation = 10% of the groups (seed 0, 92 images), rules R1/R2 in the decision log. CCPD train/val by seed; 300 held-out; test sets are whole held-out sources. Decided: regroup the 17,900 images by plate (plus dHash links) and re-split whole groups. Per label, 2,200 is train plus validation (about 2,075 train and 125 validation); the label-stratified 300 held-out is on top (37-38 per label); validation is about 1,000 in total. The 47 box/vertices-gap base images never go to held-out. Test: no plate on two sides | split command prints sizes; dHash duplicate report (notebook, until a shared helper is needed) is empty; leak checks and frozen manifests: notebooks/07_leak_check.ipynb, tests/test_freeze.py |
| Model selection | not yet (M2-M4) | YOLO nano first, small only on a clear miss; OCR by exact match under latency ceiling | results tables in the evaluation notebook, copied to README |
| Hyperparameters | not yet (M3-M4) | Ultralytics defaults; limited tuning (free T4), chosen on validation only | parameters and seed in the top cell of the training notebook, chosen on validation only |
| Evaluation | not yet (M2, M4); US text labels ready (M1b-5) | Metrics in the Evaluation section | evaluation notebook (number set in M2), using tested metric helpers from `src/alpr` |
| Error analysis | not yet (M4-M5) | Slice by derived box geometry (plate area fraction, aspect, skew), filename brightness and source; no filename area, tilt or blur; Chinese held-out reported per subset label; failure gallery; OCR error types | error-analysis notebook: slice tables, failure gallery, OCR error types |

## Milestones checklist
One at a time; verify, tick, stop.
- [x] M0 Setup: pyproject, `src/alpr/`, pytest + fixtures, remove requirements.txt, LICENSE (AGPL-3.0), fill CLAUDE.md Commands
- [x] M1a CCPD + EDA: download CCPD2019 (MD5 check, archive kept on Drive), stream-extract the stratified sample (2,200 train per subset label x 8 = 17,600 after basename dedup, + 300 held-out, seed 0; ccpd_np excluded), pack it, then EDA in notebooks/01_eda.ipynb: plots embedded in the notebook, PNGs also written to Drive (subset balance, image sizes, bbox sizes, brightness/blur/tilt, label sanity, duplicates)
- [ ] M1b Data (tick each sub-step when done):
  - [x] M1b-1 CCPD re-split by plate (+dHash links); 300 held-out stratified by label; test that no plate is on two sides
  - [x] M1b-2 CCPD filename -> YOLO boxes; cleaning counts per reason
  - [x] M1b-3 Check the three Roboflow zips: README.roboflow version and image count vs 462 / 670 / 350; record URL, version, license as shown, MD5; you look at the images (US share, quality, readable plates)
    - weakest ORB band (scores 40 to 66) of usa_v1 pairs not visually reviewed
  - [ ] M1b-3 leftovers (not done): confirm which page each came from; vet the EU candidates and OpenALPR. Dropped: re-downloading v5 non-augmented (train augmentation is allowed under the 2026-11-13 rule; valid + test are unaltered)
  - [x] M1b-4 Roles decided and the US train / validation / test assembled from the three Roboflow sets (notebooks/04_us_split.ipynb, src/alpr/roboflow.py, tests/test_roboflow.py)
    - Roles (author, 2026-11-13): one US pool of 3,963 images (samrat_v5 train 979, florida_v6 1,110, usa_v1 1,874); samrat_v5 valid + test (105, unaltered) = US test (several regions, see M1b-5), never used for tuning; validation = 10% of the groups (seed 0), one representative per group. Train folders stay augmented.
    - Leak rules: R1 removes any pool image matching a test image (dHash <= 6 or ORB >= T) with its name-copies; R2 does the same between validation and the remaining train images (same-dataset pairs use the audit thresholds 42 / 25 / 40, cross-dataset pairs use T). Name-copy expansion only for groups of at most 20 images.
    - Finding 1: T by the rule (highest of 5,000 random cross-set pairs 14, so T = 25) was wrong; chance scores reached 31. T_OVERRIDE = 42. At 42, R1 removed 0 images.
    - Finding 2: florida_v6 has one name group of 525 images (different photos, one chance match at score 49); before the cap R2 removed 544 of 1,110 Florida images. With the cap only the flagged image goes.
    - R2 removed 153 train images (3.9% of the pool): samrat_v5 12, florida_v6 20, usa_v1 121; 258 validation-group copies dropped; 87 images dropped as no plate.
    - Final: train 3,373 / val 92 / test 105 (see the decision log for per-set counts). `MyDrive/alpr/archives/us_yolo.tar` MD5 1ce491ae6a7accefdb0b9156a30f2acc.
  - [x] M1b-5 US OCR labels (notebooks/06_us_labels.ipynb, src/alpr/uslabels.py, tests/test_uslabels.py; done 2026-11-14). Spanish plate text comes from the dataset (UC3M-LP `lp_id`), so only the US plates needed labels
    - What: plate-text labels for the 105-image US test set, 129 plates (1 plate: 86 images, 2: 15, 3: 3, 4: 1), used to score the OCR engines. The set contains plates from several regions (seen while labelling: US, UK, German, Australian, Dubai and Thai plates).
    - Crops: made from the ground-truth boxes with a 10% margin per side (at least 2 px), PNG, by notebook 06 on Colab; `MyDrive/alpr/archives/us_crops.zip` MD5 c43e2910b0042d93f5de9f0d1fca1bf2 (3.7 MB; per-crop MD5s in its `index.csv`, checked after unzipping). Box width px: min 2.5, p10 14, p25 38, median 56.5, p75 81.5, p90 106.5, max 335. Crops, sheets and the labels file live in `~/alpr_crops/`, outside the repo. 19 crops were excluded as too_small because they were too small for the author to read by eye on the small sheet; these crops are under 20 px wide.
    - How the labels were made: text was proposed by Claude Code (an AI service) reading enlarged crops on contact sheets; the author compared the proposals against enlarged sheets and corrected the exceptions. The OCR engines under test (PaddleOCR, EasyOCR, fast-plate-ocr) never produced any label.
    - Final counts (129 plates): confirmed 65 (4 of them partial), guess 21, unreadable 40 (too_small 19, too_blurry 8, blanked_masked 4, non_latin 3, symbol 2, mirrored 2, box_clipped 2), not_plate 3.
    - Labels file: `~/alpr_crops/us_text_labels.csv` (columns crop_no, proposed_text, status, reason, corrected_text, final_status), MD5 c82118867fa7256d4baab25d54537255. A copy is on Drive at `MyDrive/alpr/archives/us_text_labels.csv` (uploaded by the author; its MD5 was not checked here). It holds plate text and is never in the repo. The link to the image and box is `~/alpr_crops/index.csv` (crop_no, image, label line, box).
    - Label rules: the match is case-insensitive and ignores spaces, hyphens, dots, middle dots, colons and accents. The label is the registration characters only (no state names, slogans, dealer text or stickers). A plate is non_latin only if its registration characters are not Latin letters or digits. A clipped plate is labelled with the visible characters and marked partial. The scoring text is `corrected_text` when present, otherwise `proposed_text`; the scoring status is `final_status` (readable = confirmed, guess, unreadable, not_plate).
    - Scoring rule (see Evaluation): the main OCR score uses confirmed plates only; a second number adds the guess plates; partial plates are also reported separately; unreadable and not_plate rows are not scored.
    - Checks: `python -m alpr.uslabels leakcheck` found no plate text in the repo; its 3 flags are numeric coincidences (Known limits). The counts come from `python -m alpr.uslabels counts`. Of the 129 plates, Claude Code proposed text for 85 and the author's `corrected_text` changes cover 6 (2 fixes of a proposed text, 4 partial plates marked unreadable by me); 40 are final unreadable. Status changes are not counted as corrections.
  - [x] M1b-6 UC3M-LP: ask first (4.5 GB), MD5, confirm license, convert, check whether labels contain blurred characters (notebooks/05_uc3m_check.ipynb, src/alpr/uc3m.py, tests/test_uc3m.py; run of 2026-11-14)
    - Download approved 2026-11-13; UC3M-LP.zip copied to `MyDrive/alpr/archives/`, MD5 496e3b5e66b78d231f71d85c0e5e11a3 checked (download 765.8 s). Licence as shown on the Zenodo record page: Creative Commons Attribution 4.0 International, v1, published 2024-02-01; the paper-record (CC BY-NC-ND) and GitHub (ODbL) claims were not read, the conflict stays open and no choice is made.
    - Zip: 1,975 .jpg + 1,975 .json + train.txt and test.txt; no README. The authors' split is train 1,580 / test 395; the ids match the folders exactly, no overlap.
    - Labels (one JSON per image): imageWidth, imageHeight and a list of plates, 1 to 6 per image (1,578 images have one). Each plate has `poly_coord` in pixels (4 points for 2,405 plates, 5 for 105, 6 for 37), `characters` (5 for 2,525 plates, 6 for 22) and `lp_id`. 2,547 plates (train 2,056 / test 491). No vehicle boxes.
    - Blurred characters: `lp_id` = two-letter prefix + hyphen + plate text. All 2,547 plates have exactly 2 `*`; the text after the prefix has 7 positions (2,525 plates) or 8 (22), and the visible characters are 5 or 6, so positions = visible + 2. The `*` is inferred to mark masked characters; the dataset page does not say so. 9 distinct prefixes: AD 2,155; AN 343; BD 18; BN 13; DD 8; EN 3; DN 3; ED 3; CD 1. Their meaning is unknown (not read); the prefix is not part of the text used for OCR scoring.
    - Conversion (`python -m alpr.uc3m yolo`): 1,975 found, 1,975 kept, 0 dropped; 0 images with EXIF orientation other than 1; the JSON size matched the jpg size for every image. Box = bounding rectangle of `poly_coord`, normalised. Time 433.1 s; copy to Drive 89.3 s.
    - Image sizes: width min 1,536, median 6,944, max 9,248; height min 1,536, median 4,640, max 9,248; 1,918 landscape, 57 portrait. Box area share: min 8.6e-05, median 0.0033, max 0.24; 209 plates (8.2%) under 0.0005; none over 0.5.
    - Drive artefacts (not in the repo): `uc3m_yolo.tar` MD5 e3ef306731f33095bac983338c6adb04 (images/{train,test}, labels/{train,test} = the authors' split, `data.yaml` with test: images/test, `data_all.yaml` with both folders as test, names {0: plate}); `uc3m_labels.csv` MD5 deccc9443b71c73fe247666d8466527a (contains partial plate text: Drive only, never printed or committed); `uc3m_yolo.dropped.csv` MD5 ee708d592da4e47ebd302ae7e0dd221b (empty).
    - Visual check on 12 random images: the boxes sit on the plates (checked by the author).
  - [x] M1b-7 Leak checks and the test-set freeze (notebooks/07_leak_check.ipynb, src/alpr/freeze.py, tests/test_freeze.py; done 2026-11-14). Counts, rules and MD5s only; nothing was removed from any tar.
    - Checked: MD5 and dHash <= 6 on checks 1 (US test vs CCPD train), 2a (UC3M-LP all vs CCPD train), 2b (UC3M-LP all vs the US train + validation pool), 3 (UC3M-LP test vs the authors' train), 4 (CCPD held-out vs CCPD train) and the three extra pairs (CCPD held-out vs US pool, CCPD held-out vs UC3M-LP train, US test vs UC3M-LP train). No MD5 hit anywhere. dHash hits only in check 3: 5 pairs, 5 test images, 4 train images. ORB only for check 3 (UC3M-LP test vs the authors' train, working size 1024).
    - Check 3, ORB controls: positive control 300 of 300 altered copies found at T = 42 for both working sizes (lowest inlier count 130 at 1024, 53 at 1536; tie, so 1024 was picked). Negative control UC3M-LP test x CCPD validation: 393,815 pairs, 221 stored (score >= 20), 21 at 42 or above, 1 at 60 or above (a score of 107), none from 60 to 99. Negative control for check 1 (US test x CCPD validation): 104,685 pairs, 11 stored, highest score 34.
    - Check 3, ORB result: 651 pairs stored; bands 20-29: 424, 30-41: 106, 42-59: 58, 60-99: 34, 100 and up: 29. **Threshold T3 = 60**, the lowest score at which the estimated chance pairs in check 3 (control-3 count at or above the score x 624,100 / 393,815) is under 2 (1.6 at 60; 33.3 at 42). **This replaced the earlier rule T = max(42, highest control score + 1), which gave 108 because of one control pair at 107 with none between 60 and 99. The rule was changed after the results were seen.** The control is cross-domain, so chance inside UC3M-LP may be higher than the estimate.
    - Check 3, plate text (wildcard-aware, text after the prefix, equal length): k = 5 visible positions in both plates gives 176 matching plate pairs (86 of 395 test images, 127 of 1,580 train images), all 176 with identical masked positions. k = 4 gives 27 pairs, none with identical masks; treated as chance (a decision, not proved). So the authors' split is not clean at vehicle level.
    - Exclusion list for the authors' UC3M-LP train split (names only): ORB >= 60: 42 train images; MD5: 0; dHash <= 6: 4; plate text k = 5: 127; union 151 of 1,580 (9.56%), above the 5% guard. The author approved the override because the plate-text matches look like real shared plates. List MD5 f3bb3493237ab16f896988f6598f6b33, on Drive at `MyDrive/alpr/reports/leak_check/uc3m_train_exclude.csv`, never in the repo. `uc3m_yolo.tar` is not rebuilt. The list is used only if the optional EU adaptation is trained; zero-shot on all 1,975 images is unaffected. For comparison, union (ORB, MD5, dHash, plate text) at T = 42: 168 (10.63%); at T = 108: 137 (8.67%).
    - Frozen test sets (manifest = name and MD5 of the image bytes as stored in the tar, sorted by name, LF; on Drive in `MyDrive/alpr/frozen/`, never in the repo; each re-verified against a second read of its tar): CCPD held-out, 300 images, manifest MD5 a12032f8f9d2e8c16bf4cc95c05a269b; US test, 105 images, manifest MD5 8b83bd4b5074dd7714908dc9a778f8ec; UC3M-LP, all 1,975 images (named split/name), manifest MD5 decf0504f9415596e500969c4ac616d2.
    - Not run: ORB check 1 (US test vs CCPD train) and ORB check 4 (CCPD held-out vs CCPD train). Reasons: the cost estimates changed a lot between runs (check 1: 2.0 to 4.4 h; check 4: 5.5 to 12.4 h); MD5 and dHash found nothing; control 1's highest chance score was 34; check 4 has no copy-free control; the CCPD split is by plate (M1b-1). ORB for check 1 can still be run later (the notebook cell exists, `RUN_ORB1` is False).
- [ ] M2 Evaluation harness + baselines: metrics code; shortlist 2-3 baseline detectors, score the best; score PaddleOCR / fast-plate-ocr / EasyOCR on ground-truth crops
  - [x] M2-1 Detection baseline (notebooks/08_eval_detector.ipynb): A scored once on US test, CCPD held-out, then UC3M 1,975 and the authors' 395 (done 2026-11-15; results below)
  - [ ] M2-2 OCR scoring (notebooks/09_eval_ocr.ipynb, src/alpr/metrics.py, tests/test_metrics.py): three engines on the US crops, then the UC3M crops; CPU latency. Not ticked (2026-12-19). Scoring on both sets is done for all three engines. Open: (1) latency repeats: every timing so far is a single run (PaddleOCR mixes sessions), the rule asks for several repeats with median and spread; the final latency measurement will be taken on the pipeline in M5-1; (2) notebook 09: clean rerun (it was committed with outputs, `INSTALL = True` and an out-of-order run) and the per-engine split and rename; (3) clean runs for notebooks 10 and 11 (none is claimed).
    - [x] M2-2b Reader preprocessing (professor's feedback, added 2026-12-16; extends the reader comparison; after the three engines are scored on UC3M without it): CLAHE, sharpening (US and UC3M) and perspective correction (UC3M only) with the settings declared in the Evaluation section; all three engines are scored on the US 129 crops and the UC3M authors' test split (491 plates) with every variant (US 4, UC3M 8), same engine settings. Rules in the Evaluation section (Reader preprocessing). Done 2026-12-19: UC3M results in the first 2026-12-19 entry, US results in the second (decision log below); notebook 16 was run once, top to bottom, on a fresh Colab runtime; no clean run is claimed for notebooks 12-14.
  - [ ] M2-3 Detector resolution on UC3M (professor's feedback, 2026-12-16): the baseline detector scored at imgsz 640 (control, M2-1), 960 and 1280 on UC3M (authors' 395 and all 1,975); only after M2-1 and M2-2; GPU only with the author's approval. Replaces the earlier 1280/1920 plan; 1920 is dropped (decision log). **Amended 2026-12-22: the authors' 395 only, CPU, plus a labelled extra for detector (3); see the decision log.* Scored 2026-12-22 (notebook 21; results in the decision log); not ticked, see the last line of that entry.**
  - Timing samples done (2026-11-15; 20 items per set, Colab CPU, 2 cores, Intel Xeon 2.20 GHz, Ultralytics 8.4.214, torch 2.14.1+cpu; run-to-run speed varies about 2x). These are timings only, no score, and the projections are arithmetic, not measured full runs. Nothing in M2 is ticked. Results are in the decision log below.
  - M2-1 results (baseline A, weights MD5 4e15fe9c09df4c3bd0e91c02c3ff18bf, HF commit 4ae32c182f083f1a60c3a8c1a19ad82b2674eea3; Ultralytics 8.4.214, `model.val` imgsz 640, conf 0.001, iou 0.6, seed 0, batch 1, device cpu; Colab 2-core Intel Xeon 2.20 GHz; images checked against the frozen manifests; one run per set; JSON per set on Drive at `reports/m2/<set>_imgsz640.json`; the checkpoint records training imgsz 640, so no second-size run):

    | Set | Images | Instances | mAP50 | mAP50-95 | Precision | Recall | val time |
    |---|---|---|---|---|---|---|---|
    | US test | 105 | 129 | 0.8245 | 0.5248 | 0.9554 | 0.7674 | 66 s |
    | CCPD held-out | 300 | 300 | 0.8910 | 0.5742 | 0.9655 | 0.8403 | 119 s |
    | UC3M authors' test (395) | 395 | 491 | 0.8928 | 0.4495 | 0.9608 | 0.8208 | 255 s |
    | UC3M all | 1,975 | 2,547 | 0.8580 | 0.4192 | 0.9238 | 0.8142 | 1,334 s |

  - To do before the full runs: they must be resumable (progress kept so a Colab disconnect does not restart them) and write predictions to a CSV on Drive; plate text is never printed.
  - M2-2 fast-plate-ocr full run (2026-11-15; `cct-s-v2-global-model`, ONNX on CPU, Colab 2-core Intel Xeon 2.20 GHz; notebooks/09_eval_ocr.ipynb, scored with src/alpr/metrics.py): US result below is usable; the UC3M result is **not trusted and must not be reported** (see the decision log). Not ticked.
  - To do (UC3M OCR score): find out why the wildcard score is so low. Start with aggregate counts only: prediction lengths, reference lengths, empty predictions, and the number of wrong visible positions among equal-length plates. No plate text is printed, and no alternative scoring rule is tried on the real data. Any bug found gets a decision-log entry; the declared rule stays.
  - To do (notebook 09): the version at HEAD was committed with saved outputs, `INSTALL = True` and an out-of-order run, so it must be replaced by a clean Restart and Run All before M2 is ticked.
  - Standing rule (M2 and later): each OCR engine gets its own notebook file (one for fast-plate-ocr, one for EasyOCR, one for PaddleOCR), with no `ENGINE` switch inside a shared notebook. Notebook 09 becomes the fast-plate-ocr one. Renaming and splitting are not done yet; the names of the other two are decided when they are written.
- [x] M3 Stage 1: train on CCPD, resumable on Colab (nano run done 2026-12-20, results in the decision log; the sub-box M3-1 below stays open)
  - M3-1 rule (2026-12-19): the nano-vs-small margin must be written into PLAN.md before the small run starts. The nano run (notebooks/15_train_ccpd_nano.ipynb: `yolov8n.pt`, 30 epochs, patience 0, batch 32, seed 0, imgsz 640, Ultralytics default augmentation, workers 2, cache disk, run folder `MyDrive/alpr/runs/ccpd_nano`) may go first; the small run uses the same settings. The nano run is done (2026-12-20, see the decision log; earlier text said "drafted, not run").
  - [ ] M3-1 Model size (professor's feedback, 2026-12-16): YOLO nano vs small, same data, seed, epochs and settings, compared on the validation sets only (CCPD validation 997; US validation 92 is small and noisy). Margin declared 2026-12-20 (decision log), before the small run: small replaces nano only if its CCPD validation mAP50-95 is at least 0.01 higher than nano's 0.8760; otherwise nano stays. Test sets are not used for this choice. Size in parameters, GFLOPs and CPU latency is reported with it (the nano choice is driven by the CPU deployment).
- [ ] M4 Stage 2: fine-tune on US/EU-weighted mix; US/EU-only ablation; Chinese held-out report; error analysis
  - M4 design (author's decisions, 2026-12-20, declared before any stage-2 run or score; nano first, M3-1 small comes after M4):
    - Detectors: (3) US/EU only, starts from `yolov8n.pt` (COCO); (4) CCPD then US/EU, starts from `MyDrive/alpr/runs/ccpd_nano/weights/best.pt` (MD5 66121d77e129e559240a229480e4d3b0). Identical data and settings; the only difference is the starting weights. No CCPD replay: the "US/EU-weighted mix" is US plus UC3M-LP.
    - Data (both): US train 3,373 images (`us_yolo.tar`, M1b-4) + the authors' UC3M-LP train split minus the 151-image exclusion list (1,580 - 151 = 1,429; M1b-7) minus a validation slice of about 10% of the 1,429 (about 143), taken by whole groups of images that share a plate (the same vehicle never sits on both sides, seed 0; rule (b)). About 1,286 UC3M images train, about 4,660 images in total. Validation = US validation 92 + the UC3M slice (about 235 images); CCPD validation 997 is reported, not used to select. No test image is used for training or selection. The UC3M-LP licence conflict stays open (Datasets table).
    - Data artefact (built 2026-12-20 by notebooks/17b_build_stage2_data.ipynb on Colab CPU; on Drive, never in the repo, contains UC3M-LP images so never shared): `archives/stage2_yolo.tar`, 3,515.2 MB, MD5 364a47752c340e885e2bac64064f62ea; `archives/stage2_yolo.tar.split.csv` (image, source, split, group; no plate text), MD5 69154ff9a79a46c19ce19565c91c6a9b. Counts: US train 3,373, US val 92; UC3M excluded 151, UC3M train 1,286, UC3M val 143 (126 plate groups out of 1,273 in total, none on both sides); folders train 4,659 / val_us 92 / val_uc3m 143. The UC3M image names are 5-digit ids. Layout: images|labels / train, val_us, val_uc3m, `data.yaml` (val = both val folders), `data_val_us.yaml`, `data_val_uc3m.yaml`.
    - Settings (both, base case): nano, imgsz 640, 40 epochs, `patience=0`, batch 32, seed 0, `optimizer='AdamW'`, `lr0=0.002`, `momentum=0.9`, `warmup_bias_lr=0.0`, `freeze=0` (amended 2026-12-20, before any stage-2 run: this reproduces what `optimizer=auto` chose in stage 1, which in 8.4.250 is AdamW, `lr0` 0.002, Adam beta1 0.9 and `warmup_bias_lr` 0.0; the defaults would be 0.937 and 0.1, and `auto` ignores `lr0`, so everything is set explicitly; `optimizer`, `momentum` and `warmup_bias_lr` are fixed in every sweep trial; only `lr0` and `freeze` vary), Ultralytics default augmentation, workers 2, `cache=False` (was `'disk'`; changed 2026-12-21, Kaggle disk limit, see the decision log), AMP. The best epoch is chosen by Ultralytics fitness on the combined validation set. Resumable: checkpoints to Drive every epoch, `resume=True` after a disconnect (run folders `runs/us_eu_only`, `runs/ccpd_then_useu`, plus one per sweep trial). Single seed; no confidence intervals.
    - Order: (a) base run of (3) and base run of (4); (b) the M4-1 sweep on (4) only; (c) no rerun of (3) (changed 2026-12-21: the earlier plan reran (3) with the winning setting); (d) each final model (the two base runs, plus the trial as "detector 4, tuned" if it wins) is scored once on the US test 105, UC3M authors' test 395 and CCPD held-out 300 (CPU, as in notebook 17). UC3M all (1,975) is **not** reported for these models: it contains their training images. Validation numbers (US, UC3M slice, CCPD) are reported per detector and per trial.
    - Platform (author's decisions, 2026-12-20, because the Colab GPU quota is used up): the M4 training may run on Colab or on Kaggle (free GPU, no Drive) with the same notebooks 18 and 19; a path cell switches the platform. The declared settings (data, start weights, optimizer and its values, epochs, patience, seed, imgsz, batch, workers, cache, sweep space, selection metric) are unchanged (`cache` was changed later, see the 2026-12-21 entry); only the paths differ. Kaggle inputs are private datasets (never public; the Kaggle notebook is private too): `alpr-stage2` (`stage2_yolo.tar` uploaded as `stage2_yolo.tar.bin`, same bytes, MD5 364a47752c340e885e2bac64064f62ea), `alpr-ccpd-yolo` (`ccpd_yolo.tar.bin`, MD5 bd44986acd6691a4f90fbea1e6017682; used only by the optional CCPD validation cell) and `alpr-ccpd-nano` (`ccpd_nano_best.pt`, MD5 66121d77e129e559240a229480e4d3b0). They hold UC3M-LP and CCPD images and the stage-1 weights on a third-party service, private as on Drive; the UC3M-LP licence conflict stays open (Datasets table). Every MD5 is still checked; if Kaggle unpacks an upload into a folder tree, the notebook stops. Kaggle keeps `/kaggle/working` only for a committed (Save & Run All) run; an earlier run folder can be restored by attaching that output as an input. Test scoring stays on Colab CPU (the final weights are copied to Drive).
    - Hardware and environment: the platform, GPU name, GPU count, torch, Python, CPU and Ultralytics version are written to each run's `reports/m4/<run name>_val.json`. Stage 1 was trained on Colab (Tesla T4, torch 2.14.1+cu130, Python 3.13.18, Ultralytics 8.4.250); stage-2 runs on Kaggle may use a different GPU model, torch, CUDA and Python (known only from the recorded values), and sweep trials may run on different hardware. So stage 1 and stage 2, and possibly sweep trials, may not have been run in one controlled environment, and seed 0 does not make runs exactly reproducible across hardware; no run is repeated to measure that.
    - After M4: M3-1 (small); stage 2 is retrained on small only if small passes the declared margin and time allows.
    - Cost (arithmetic from M3's 302 s per epoch over 17,553 images, about 0.0172 s per image-epoch; not measured for stage 2): about 84 s per epoch, about 1 h per 40-epoch run including a one-off 5 to 10 min cache build for the large UC3M images (a guess). Planned runs: 2 base + 3 further sweep trials + 1 rerun of (3) = 6 runs, about 6 to 7 GPU-hours on the free T4. (Changed 2026-12-21: 3 runs, the 2 base runs and 1 trial; see the decision log.)
    - Checked in the Ultralytics 8.4.250 source (2026-12-20, read, not run): `freeze=10` freezes modules 0 to 9 (the whole yolov8n backbone; the neck and Detect head stay trainable; `.dfl` is always frozen); `lr0` is used when `optimizer='AdamW'` is set; and BatchNorm statistics in frozen layers do not update, because the trainer puts those BatchNorm2d modules in eval mode at the start of every epoch (`_model_train`).
  - [ ] M4-1 Hyperparameter sweep (professor's feedback, 2026-12-16): scored on validation sets only (CCPD validation, US validation), never on a test set. The search space (parameters, ranges or values, number of trials, metric, seed) is written into PLAN.md before the first trial; it is not widened afterwards. Every trial is reported, not only the best. Limited by the free T4. **Search space declared 2026-12-20, before the first trial:** detector (4) only; `lr0` in {0.002, 0.0005} x `freeze` in {0, 10} = 4 trials, the base case (`lr0` 0.002, `freeze` 0) is one of them; everything else fixed as in the M4 design (nano, imgsz 640, 40 epochs, batch 32, seed 0, AdamW with `momentum` 0.9 and `warmup_bias_lr` 0.0, default augmentation, same data and validation set); metric = mAP50-95 on the combined validation set (US 92 + UC3M slice) at each trial's best epoch; the trial with the highest value wins, a tie to four decimals goes to the base case; no margin is declared, so the winner can be within noise; every trial is reported. The space is not widened afterwards. **Changed 2026-12-21, before any further run (a change to the declared plan, made because of time; not post-hoc selection):** only the base case and one trial are run, both detector (4): the trial is `lr0` 0.0005, `freeze` 0 (run `ccpd_then_useu_lr0.0005_fr0`). (`lr0` 0.002, `freeze` 10), (`lr0` 0.0005, `freeze` 10) and the rerun of (3) are not run. The winner rule and "every trial is reported" are unchanged; see the decision log.
  - Final detectors (2026-12-21; chosen on validation only, see the run 3 entry in the decision log; weights on Drive under `MyDrive/alpr`):

    | Detector | `best.pt` | MD5 |
    |---|---|---|
    | (3) US/EU only | `runs/us_eu_only/weights/best.pt` | 7d78697367f6e034a939daa913a016cb |
    | (4) CCPD then US/EU | `runs/ccpd_then_useu/weights/best.pt` | 903d4338732cb4d71e844640240abd60 |

- [ ] M5 Pipeline: detect -> crop -> OCR CLI; final engine choice
  - [ ] M5-1 Pipeline evaluation with timing (professor's feedback, 2026-12-16): the chosen detector and the chosen reader run end to end on the US test, UC3M and CCPD held-out; end-to-end exact match (UC3M by the revised rule c) and per-stage and total CPU latency per image (detector, crop, reader), with the machine printed, several repeats, median and spread. Compared with the 500 ms ceiling; reported, not tuned. **Amended 2026-12-22: detector (3), reader fast-plate-ocr, US test and UC3M authors' 395 only (CCPD dropped); see the decision log. Main pipeline scored 2026-12-22 (notebook 22; results in the decision log); not ticked.**
- [ ] M6 Report + deploy: README tables with reproduce commands, ONNX export, minimal Gradio Space (CPU)
- [ ] M7 (optional, last) Video/webcam inference
- [ ] M8 (optional) Post-submission cleanup: move training/eval logic from notebooks into src/alpr CLIs, keep notebooks as thin reports, verify results match the tagged submission

Context: progress presentation on 15 Nov 2026; project due December. No scope cuts, no day-by-day schedule. The professor has the dataset and will test claims, so everything done or skipped needs a reason (see Pipeline coverage).

## Definition of done
- Gated: every claim reproduces from README commands, and results are reported honestly for all models and engines (including if the baseline wins, with an explanation). Goal, not gated: the main model beats the pretrained baseline on mAP@0.5:0.95 on the US/EU test set. No reading-accuracy floor yet; revisit after M2.
- Reported, not gated: ablation vs main, Spain (EU), US and Chinese reading accuracy for all three engines, CPU latency.
- Tests pass; no datasets, weights or `runs/` in git; boxes through M6 ticked; README lists data sources and licenses and notes "weights license unstated" for fast-plate-ocr.
- Hugging Face Space live, stating which engine and weights it uses.

## Decision log
2026-11-09 (author's decisions):
- Licenses rule replaces the tier system: no tiers, no tier C exception. Record URL, version, checksum and license as shown on the page; no images or archives committed or redistributed; published weights are chosen at deploy time; README lists sources and licenses.
- Roles of the three Roboflow sets (350, 462, 670) are open until M1b-3/4. A source is never both train and test. dHash checks, no augmented copies, split by source stay.
- Plate-text labels are AI-proposed, human-verified; PaddleOCR, EasyOCR and fast-plate-ocr never make them. Crops are read by Claude Code.
- All zips go in `MyDrive/alpr/archives` (private, unshared). Crops for reading live in `~/alpr_crops/` on the PC, outside the repo.
- Downloaded versions: Objects In The Wild v6, license-plate-usa v1, Roboflow License Plates v5 (augmented; re-download non-augmented before use). M1b-3 checks counts 462 / 670 / 350 and which page each zip came from.
- Four detectors (baseline untouched, CCPD only, US/EU only, CCPD then US/EU); CCPD re-split by plate; OpenALPR is a candidate to check in M1b-3.
- Data-availability finding and licensing reasoning recorded under Presentation notes.

2026-11-11:
- M1b-2 largest-box check (notebooks/02_ccpd_yolo_check.ipynb, step 6b). Over all 17,853 kept images, max |YOLO box - filename box| = 0.0008 px: the converter is exact. The filename box equals the rectangle around the 4 vertices (median gap 0.0% in all three size buckets; the max stays below 10% only because the box_gap filter already dropped the larger gaps). The largest boxes look loose because CCPD boxes are upright rectangles around the 4 marked corners, and large tilted plates leave empty corners; in one image the corner marks look slightly above the plate (seen by eye, not measured). No rebuild of `ccpd_yolo.tar`; M1b-2 stays ticked. Consequence: mAP@0.5:0.95 may be lower on large tilted plates (see Known limits).
- M1b-3 Roboflow audit (notebooks/03_roboflow_audit.ipynb; audit only, no roles decided). MD5s and licences are in the Datasets table.
  - Sets and counts: samrat_v5 350 images (245/70/35 train/valid/test); florida_v6 462 (324/92/46); usa_v1 670 (602/34/34). All three counts match the dataset pages. The exported train folders are augmented and larger: 979 / 972 / 1,806 images; valid and test have the page counts.
  - Methods: dHash (Hamming <= 6) and ORB local features (500 features, Lowe ratio 0.75, RANSAC partial affine; the inlier count is the score).
  - Controls: on 30 synthetic altered copies per set (rotated, cropped, noised), dHash recall was 0/30 in every set; ORB recall was 0.93 (samrat_v5 at 42), 0.93 (florida_v6 at 25), 0.97 (usa_v1 at 40). So dHash alone misses altered copies.
  - ORB thresholds are set per dataset by hand: samrat_v5 42, florida_v6 25, usa_v1 40. Reason: a rule of "trimmed 99.5th percentile of random different-source pairs, floor 12" gave 12, too low for samrat_v5 (highest ORB score among its 20,000 random different-source pairs: 39; in the full search 2 pairs score 30 or more and none 50 or more; the highest full-search score is not recorded) and for usa_v1; the first rule (99.95th percentile) was pulled too high (83 for usa_v1) by real duplicates among the random pairs.
  - Results: samrat_v5 has 0 cross-split pairs by ORB and by dHash. florida_v6 has copies across every split (train x valid 419 pairs, train x test 207, valid x test 28; only 3 of these are different-source names), so name grouping captures nearly all copies, and its valid and test are not usable as a test. usa_v1: train x valid 63 pairs (60 with different file names), train x test 61 (57 different names), valid x test 4 (all different names); about 20 of 34 valid and 20 of 34 test images have a twin in train. Name grouping fails for usa_v1, so near-duplicate clusters (ORB) are needed.
  - Pairs viewed for usa_v1 (scores about 67 to 299) are the same plate or car, or the same road scene from a video camera with a different vehicle in view.

2026-11-13 (author's decisions; M1b-4, notebooks/04_us_split.ipynb):
- Roles: the three Roboflow sets form one US training pool of 3,963 images (samrat_v5 train folder 979, florida_v6 all splits 1,110, usa_v1 all splits 1,874). samrat_v5 valid + test (70 + 35 = 105 images, not augmented) are the US test set, never used for tuning. This is an exception to "a source is never both train and test", justified by the audit (0 cross-split pairs in samrat_v5 by ORB 42 and dHash). The exported train folders stay augmented. Validation = 10% of the groups (seed 0), one representative per group, from the pool. Tools: ORB (500 features) and dHash <= 6.
- Rule R1: any pool image matching a test image (dHash <= 6 or ORB >= T) is removed with its name-copies. Rule R2: the same between validation images and the remaining train images; same-dataset pairs use the audit thresholds (samrat_v5 42, florida_v6 25, usa_v1 40), cross-dataset pairs use T. No image is reviewed by hand.
- T fix: the first run chose T by the rule (highest of 5,000 random cross-set pairs = 14, so T = 25 at the floor). Wrong: the top-20 evidence sheet showed the highest scores (31, 28, 25) were unrelated image pairs, and R1 removed 537 of 3,963 pool images (13.6%), 530 of them Florida name-copies from 2 false matches. Fix: T_OVERRIDE = 42 (the audit's samrat_v5 threshold; chance scores reached 31 against the pool and 39 inside samrat_v5). At T = 42, R1 removed 0 images: no test image has a copy in the pool.
- Cap: florida_v6 has one name group of 525 images (stem "i_jpg"); every other group in every set has at most 10 (samrat_v5 max 4, usa_v1 max 10). Its members are different photos (dashboard views, parking lots), seen on a contact sheet; the one ORB match that flagged it (score 49, cross-set vs a usa_v1 validation image) was a chance match. Before the cap, R2 removed 544 of 1,110 Florida images (49%), 540 of them as name-copies. Fix: NAME_COPY_CAP = 20; for a larger group only the directly flagged image is removed.
- R2 after the cap: 153 train images removed (3.9% of the pool): samrat_v5 12 (3 groups), florida_v6 20 (4 groups), usa_v1 121 (94 groups); 258 validation-group copies dropped. Some samrat_v5 and florida_v6 groups matched usa_v1 validation images at scores 44 to 92 (cross-dataset duplicates; not viewed).
- Final: train 3,373 / val 92 / test 105 images. florida_v6 train 967 (447 in normal groups = 86 photos, plus 520 in the oversize group; no photo count claimed for it), val 12; samrat_v5 train 875 (219 photos), val 23, test 105; usa_v1 train 1,531 (565 photos), val 57. 87 images dropped as no plate (florida_v6 62, usa_v1 25).
- Artefacts on Drive (not in the repo): `MyDrive/alpr/archives/us_yolo.tar`, MD5 1ce491ae6a7accefdb0b9156a30f2acc (VM copy checked), layout images/{train,val,test}, labels, data.yaml with names {0: plate}; `us_yolo.removed.csv`, `us_yolo.dropped.csv`, `us_yolo.groups.csv` beside it. Code: src/alpr/roboflow.py, tests/test_roboflow.py (30 tests pass), notebooks/04_us_split.ipynb.
- Box check (all splits, 4,432 boxes): median area share 0.0098, max 0.8969; boxes drawn on samples in train, val and test sit on the plates. Counts of tiny and large boxes are under Known limits.

2026-11-14 (author's decisions; M1b-5):
- New final status `guess` for plates too blurry to read where the proposed text is kept. The counts report four groups separately (confirmed, guess, unreadable by reason, not_plate). The main OCR score never uses guess labels; a second number adds them.
- Clipped plates are labelled with the visible characters and marked `partial` (a reason allowed on readable rows), reported separately.
- The colon was added to the match rule (with spaces, hyphens, dots, middle dots and accents).
- The leak check stays unchanged (5+ characters, compact match): a hand review of its 3 flags found only numeric coincidences, and a stricter rule could hide real digit-only plates.
- 19 crops were excluded as too_small because they were too small for the author to read by eye on the small sheet; these crops are under 20 px wide.

2026-11-14 (author's decisions; M1b-7 plan):
- Policy: a match never touches a test image; the training-side image and its name-copies (groups of at most 20) are removed, automatically, with no pair-by-pair review. Guard: if a rule would remove more than 5% of a training set, the script stops and reports counts by score band instead of removing.
- ORB only for US test vs CCPD train, UC3M test vs UC3M train (plus plate text, wildcard-aware) and CCPD held-out vs CCPD train; whether to run it is decided after the timing (notebooks/07_leak_check.ipynb). All other cross-set pairs: MD5 and dHash only. No GPU unless the timing shows the approved checks are too slow, and then only after asking.
- Freeze: one manifest (name, MD5) each for CCPD held-out 300, US test 105 and UC3M 1,975 on Drive outside the repo; PLAN.md gets only each manifest's own MD5 and the counts.

2026-11-14 (author's decisions; M1b-7 results):
- T3 change: the ORB threshold for check 3 is T3 = 60 (lowest score where the estimated chance pairs in check 3 is under 2). It replaces max(42, highest control score + 1) = 108, which one control pair at 107 had set. The rule was changed after the results were seen; the control is cross-domain.
- Guard override: the 5% guard would stop the UC3M-LP train exclusion list (151 of 1,580 = 9.56%). The author approved the override because the plate-text matches look like real shared plates. The list is on Drive and is used only if the optional EU adaptation is trained; `uc3m_yolo.tar` is not rebuilt; zero-shot on all 1,975 images is unaffected.
- Plate text: k = 5 matches (176 pairs, all with identical masked positions) are treated as shared plates; k = 4 matches (27 pairs, no identical masks) are treated as chance.
- ORB for check 1 and check 4 is not run (reasons in M1b-7); ORB for check 1 can be run later. Checks 2a, 2b and the three extra pairs were MD5 and dHash only.
- Freeze: the three test sets (CCPD held-out 300, US test 105, UC3M-LP 1,975) are frozen by manifests on Drive; the manifest MD5s are in M1b-7.

2026-11-15 (author's decisions; M2 plan, declared before any score):
- Order: M2-1, then M2-2, then M2-3; inside each, small sets first (Part 1: US test and CCPD held-out before UC3M; Part 2: US crops before UC3M crops). M2-3 only after M2-1 and M2-2; ask before using the GPU.
- Baseline (revised the same day): candidate A only (C = open-image-models and a 401 model dropped; B kept only as a fallback if A cannot be scored). No validation comparison; A is scored once on the test sets. Reason for dropping B: its page flags a pickle scan with 23 imports, it reports no metrics and its dataset source is unverified. Weights are loaded in a fresh runtime before Drive is mounted: download to the VM disk, record the MD5 and HF commit, load, then mount Drive and copy. mAP: `model.val(conf=0.001, iou=0.6, seed=0)`, same code and imgsz for every detector; mAP50 and mAP50-95 reported; native-size run only if a detector's native size differs from 640 (A is 640).
- OCR engine configurations (fixed; no change after scores): PaddleOCR 3.7.0 `lang="en"`, document orientation / unwarping / textline orientation off, `enable_mkldnn=False` (added 2026-11-15, see the entry below), detection + recognition, default models for `en` (resolved model names are printed and recorded here before scoring); EasyOCR `Reader(['en'])`, detection + recognition, default settings; fast-plate-ocr `LicensePlateRecognizer("cct-s-v2-global-model")`, recognition only (global model for all sets because the US test spans several regions; its docs call it the recommended default and do not call it deprecated; weights licence unstated). Engines that clash on dependencies are installed one per fresh Colab runtime; download sizes are reported first.
- US OCR report, four numbers: confirmed 65 (includes the 4 partial), confirmed without partial 61, confirmed plus guess 86, and the 4 partial alone. UC3M: wildcard match on the text after the prefix.
- Latency: Colab CPU (CPU model and core count printed), several repeats, median and spread; if an engine's median is over 500 ms it is reported, not tuned.
- `us_text_labels.csv` on Drive is a byte copy of the local file; the OCR notebook asserts MD5 c82118867fa7256d4baab25d54537255 on load and stops if it differs.

2026-11-15 (M2-2, PaddleOCR on Colab CPU; no Paddle score existed before this change):
- The timing sample of notebooks/09_eval_ocr.ipynb (ENGINE='paddle', Colab CPU, Python 3.13, paddleocr 3.7.0, paddlepaddle 3.3.1, paddlex 3.7.2) failed in the warm-up `predict` with `NotImplementedError: ConvertPirAttribute2RuntimeAttribute not support [pir::ArrayAttribute<pir::DoubleAttribute>] (onednn_instruction.cc:116)`. Upstream: PaddlePaddle issue 77340 (CPU oneDNN regression in 3.3.0; downgrading to 3.2.2 is the reported workaround).
- Change: the PaddleOCR constructor gets `enable_mkldnn=False` (a documented constructor argument in the paddleocr 3.7.0 source; its default is True; on CPU False selects `run_mode="paddle"`). The pins in uv.lock (paddleocr 3.7.0, paddlepaddle 3.3.1) are kept. Chosen over pinning paddlepaddle 3.2.2 because it is the smaller change. Fallback if it still fails: pin paddlepaddle 3.2.2 (it has a cp313 manylinux x86_64 wheel; paddleocr 3.7.0 requires only `paddlex[ocr-core]>=3.7.0,<3.8.0` and paddlex 3.7.2 does not declare a paddlepaddle requirement).
- Consequence: latency is measured with oneDNN off, so it may be slower than with oneDNN; the report says so. Not verified: that the switch removes the error (Paddle was not run), and what paddlex does with `run_mode` (its source was not read).

2026-11-15 (M2 timing samples; timings only, not scores; the projections are arithmetic, not measured full runs):
- Setup: Colab CPU, 2 cores, Intel Xeon 2.20 GHz, 20 items per set, speed varies about 2x between runs. No mAP and no OCR accuracy was recorded from these samples.
- Baseline detector A (Babblu2821/alpr-plate-detector `best.pt`): HF commit 4ae32c182f083f1a60c3a8c1a19ad82b2674eea3, MD5 4e15fe9c09df4c3bd0e91c02c3ff18bf, 22.52 MB, licence tag mit (uploader's claim, not verified), one class `license_plate`, task detect, 11,125,971 parameters, 28.4 GFLOPs, Ultralytics 8.4.214, torch 2.14.1+cpu. Copy on Drive: `weights/baseline_A_best.pt`.
- Detector predict median per image at imgsz 640: US 518 ms, CCPD 358 ms, UC3M authors' 395 557 ms. Projected full `model.val`: US 1.2 min, CCPD 1.9 min, UC3M 395 about 6.5 min, UC3M all 1,975 about 33 min.
- OCR median per plate (US crops / UC3M crops): fast-plate-ocr 76 / 80 ms; EasyOCR 209 / 2,899 ms (max 30,018 ms); PaddleOCR 582 / 2,241 ms (max 20,685 ms). The UC3M crop step (decode and crop) takes about 200 to 220 ms per plate. Install sizes: fast-plate-ocr 28 MB; EasyOCR about 4 MB plus 98.3 MB of model files; PaddleOCR 223 MB of known wheels plus a numpy change.
- PaddleOCR models resolved for `lang='en'`: PP-OCRv6_medium_det and PP-OCRv6_medium_rec.
- PaddlePaddle CPU/oneDNN fix: the first Paddle run failed in the oneDNN path (PaddlePaddle issue 77340). The engine arguments changed (`enable_mkldnn=False` in the PaddleOCR constructor); the pins stay as in uv.lock (paddleocr 3.7.0, paddlepaddle 3.3.1). No Paddle score existed before the change. Details are in the earlier 2026-11-15 entry on PaddleOCR on Colab CPU.
- Note on the 500 ms ceiling: it is for the whole pipeline (detector plus OCR). The baseline detector alone takes about 360 to 560 ms on this CPU, and two OCR engines (EasyOCR and PaddleOCR on UC3M crops) exceed 500 ms alone on this CPU. No decision is taken from timing: OCR is chosen by accuracy on the human-verified crops, with speed as a constraint.

2026-11-15 (M2-1 results, baseline A; Part 1 ticked, M2 itself not ticked):
- Settings, weights and machine as in the M2 entry. Each set's numbers are also on Drive as `reports/m2/<set>_imgsz640.json`.

| Set | Images | Instances | mAP50 | mAP50-95 | Precision | Recall | val time |
|---|---|---|---|---|---|---|---|
| US test | 105 | 129 | 0.8245 | 0.5248 | 0.9554 | 0.7674 | 66 s |
| CCPD held-out | 300 | 300 | 0.8910 | 0.5742 | 0.9655 | 0.8403 | 119 s |
| UC3M authors' test (395) | 395 | 491 | 0.8928 | 0.4495 | 0.9608 | 0.8208 | 255 s |
| UC3M all | 1,975 | 2,547 | 0.8580 | 0.4192 | 0.9238 | 0.8142 | 1,334 s |

- Notes: these are single runs without confidence intervals. The US test set is small (105 images, 129 plates), so its numbers are noisy. Whether the baseline saw our test images is unverifiable (it can only inflate its score, see the Baseline rule). The instance counts equal the label counts of each set (129, 300, 491, 2,547).
- UC3M has 2,547 plates in 1,975 images. Cost arithmetic for the UC3M OCR run therefore uses 2,547 plates, not 1,975 (no earlier line in this file assumed one plate per image; the correction is recorded here). Arithmetic from the 20-plate timing medians, not a measured run: crop step 2,547 x 0.20 to 0.22 s = 8.5 to 9.3 min; fast-plate-ocr 2,547 x 0.080 s = 3.4 min; PaddleOCR 2,547 x 2.241 s = 95 min; EasyOCR 2,547 x 2.899 s = 123 min (the timing samples had maxima of 20.7 s and 30.0 s, so real totals may be higher).

2026-11-15 (M2-2, fast-plate-ocr full run; Part 2 not finished, M2 not ticked):
- Engine and setup: fast-plate-ocr `cct-s-v2-global-model`, ONNX on CPU, Colab 2-core Intel Xeon 2.20 GHz, full run of notebooks/09_eval_ocr.ipynb, scored with src/alpr/metrics.py. Declared configuration unchanged. Predictions are on Drive under `reports/m2/` (never printed or committed).
- US (129 crops; crop step 0.1 s, OCR step 9.0 s = 69 ms per crop; excluded: 40 unreadable, 3 not_plate), scoring as declared (exact match, CER micro):

| Group | Plates | Exact | Exact rate | CER |
|---|---|---|---|---|
| confirmed | 65 | 58 | 0.8923 | 0.0275 |
| confirmed without partial | 61 | 57 | 0.9344 | 0.0157 |
| confirmed plus guess | 86 | 74 | 0.8605 | 0.0301 |
| partial (reported separately) | 4 | 1 | 0.2500 | 0.2778 |

- UC3M-LP (2,547 plates; crop step 442 s, OCR step 158 s = 62 ms per plate): the wildcard score came out at 29 of 2,547 (0.0114) over all plates and 9 of 491 (0.0183) on the authors' test plates. **NOT a trusted result and not to be reported:** it is far below the US result with the same engine and it is unexplained. Checked by reading the code: `metrics.wildcard_match`, `uc3m._text` and the crop code match the declared rule (prefix removed from the label only, `*` accepts any one character, equal length required, boxes are the polygon bounding rectangle as fractions of the image). The cause is not yet known. The declared rule (UC3M-LP rule c) stays; no other scoring rule is tried on the real data.
- Next step (to-do in the M2 entry): diagnose with aggregate counts only (prediction lengths, reference lengths, empty predictions, wrong visible positions among equal-length plates), no plate text printed. Any bug found gets its own decision-log entry.
- Notebook 09 at HEAD (commit 25d23df) was committed with saved outputs, `INSTALL = True` and an out-of-order run, so it must be replaced by a clean version before it is relied on.

2026-12-14 (M2-2, diagnosis of the UC3M fast-plate-ocr score; counts only, from the author's Colab run; no scoring rule, code or score changed):
- 2,547 labels and 2,547 predictions; no empty predictions; no prefix or case effect; no prediction fits another plate's label.
- Prediction lengths: 4: 9, 5: 1,401, 6: 1,073, 7: 64; label text lengths: 7: 2,525, 8: 22. Predictions are 1 to 3 characters shorter than the label in 2,485 plates (1: 1,056; 2: 1,419; 3: 10) and equal in length in 62.
- In 2,227 of the length-mismatched plates all visible label characters appear in the prediction in order.
- Reading (inferred from these counts, positions not checked): the model mostly skips the masked (`*`) characters, so the equal-length wildcard rule rejects the prediction. The 29 of 2,547 is a length-mismatch artifact, not reading accuracy, and is not to be reported. The other 258 length-mismatched plates are not explained by skipping alone.
- POST-HOC diagnostic, not a score: fast-plate-ocr prediction equals the UC3M label with `*` removed in 1,284 of 2,547 plates (245 of 491 test plates); the declared rule and result are unchanged
- If a Spanish reading score is wanted, fix the rule before running EasyOCR and PaddleOCR on UC3M.

2026-12-14 (M2-2, box-joining rule; author's decision, made before any EasyOCR or PaddleOCR score):
- Engines with a text detector (EasyOCR, PaddleOCR) return several text boxes per crop. One plate string = the boxes whose height is at least half the height of the tallest box, joined in the engine's own order. No confidence filter. Height = max y minus min y of the box points.
- PaddleOCR will use the same rule. fast-plate-ocr is recognition only and returns one string, so the rule does not apply to it.

2026-12-14 (M2-2, EasyOCR on the US crops; Colab CPU, easyocr 1.7.2, `Reader(['en'])`, box-joining rule fixed beforehand; notebooks/10_eval_easyocr.ipynb; M2 not ticked):
- 129 crops; excluded from scoring: 40 unreadable, 3 not_plate; empty predictions: 45 of 129; median 143 ms per crop (IQR 76-233, max 1,233). UC3M not run (Spanish rule not fixed).

| Group | Plates | Exact | Exact rate | CER |
|---|---|---|---|---|
| confirmed | 65 | 10 | 0.1538 | 0.5000 |
| confirmed without partial | 61 | 10 | 0.1639 | 0.4974 |
| confirmed plus guess | 86 | 11 | 0.1279 | 0.5537 |
| partial (reported separately) | 4 | 0 | 0.0000 | 0.5556 |

- Empty predictions per group: confirmed 4 of 65 (includes the partial plates); partial 1 of 4; guess 4 of 21; unreadable 36 of 40; not_plate 1 of 3 (45 in total).
- Confirmed plates with a non-empty prediction: exact 10 of 61 (0.1639). This is a different set of 61 from "confirmed without partial" in the table.
- **Empty predictions do not explain the low score:** most are on unreadable plates, which are not scored, and leaving out the 4 empty confirmed plates only moves the exact rate from 0.1538 to 0.1639.

2026-12-14 (M2-2, PaddleOCR on the US crops; Colab CPU, paddleocr 3.7.0, paddlepaddle 3.3.1 (pinned), `lang='en'`, PP-OCRv6_medium_det and PP-OCRv6_medium_rec, box-joining rule fixed beforehand; single run; notebooks/11_eval_paddleocr.ipynb; M2 not ticked):
- 129 crops; excluded from scoring: 40 unreadable, 3 not_plate; empty predictions: 23 of 129; median 465 ms per crop (IQR 417-649, max 1,869). UC3M not run (Spanish rule not fixed).

| Group | Plates | Exact | Exact rate | CER |
|---|---|---|---|---|
| confirmed | 65 | 50 | 0.7692 | 0.0825 |
| confirmed without partial | 61 | 48 | 0.7869 | 0.0759 |
| confirmed plus guess | 86 | 60 | 0.6977 | 0.0960 |
| partial (reported separately) | 4 | 2 | 0.5000 | 0.2222 |

- Empty predictions per group: confirmed 2 of 65 (includes the partial plates); partial 0 of 4; guess 0 of 21; unreadable 21 of 40; not_plate 0 of 3 (23 in total).
- Confirmed plates with a non-empty prediction: exact 50 of 63 (0.7937).

2026-12-16 (M2-2, Spanish scoring rule; author's decision, made before any EasyOCR or PaddleOCR UC3M score):
- Rule (c) revised: a UC3M prediction is correct if, after normalisation and on the text after the prefix, it (1) passes the declared wildcard match (equal length, each `*` accepts one character) OR (2) equals the label text with every `*` removed. Code: `metrics.uc3m_match`, test `test_uc3m_match`. A label of only `*` accepts only form (1).
- Reason: the fast-plate-ocr diagnostic (2026-12-14) showed the model mostly skips the masked characters, so equal-length matching measured length, not reading. Form (2) accepts engines that skip them; form (1) accepts engines that read something in their place.
- **Post-hoc caveat:** the rule was chosen after seeing the post-hoc diagnostic on fast-plate-ocr (prediction equals the label with `*` removed in 1,284 of 2,547 plates, 245 of 491 test plates). It is not independent of that result. It is fixed before any EasyOCR or PaddleOCR UC3M run and is not to be changed after their scores.
- Secondary, labelled: the wildcard-only fast-plate-ocr result under the original rule, 29 of 2,547 (0.0114; 9 of 491 on the authors' test plates), stays on record as a length-mismatch artifact, not reading accuracy. Every UC3M table reports the revised rule as the headline and the wildcard-only number beside it, labelled.


2026-12-16 (professor's feedback added to the plan; no code, no score; author's decisions):
- Added: M2-2b reader preprocessing (CLAHE, sharpening, perspective correction, UC3M only, all three engines with and without; settings fixed before scoring; no tuning on test); M2-3 reworked as detector resolution 640/960/1280 on UC3M; M3-1 nano vs small on validation; M4-1 hyperparameter sweep on validation with the search space declared first; M5-1 pipeline evaluation with timing.
- M2-3: the earlier 1280/1920 sizes are replaced by 640/960/1280 (author's decision). UC3M only: the US sets were exported at 416/640 px, so a higher resolution cannot add detail there.
- Still open (to declare before the related run, in the sections above): preprocessing settings and the polygon fallback for 5- and 6-point plates; the nano-vs-small margin; the sweep search space.

2026-12-16 (M2-2, fast-plate-ocr UC3M rescore under the revised rule; rescored from the saved predictions on Drive, no model rerun, notebooks/09_eval_ocr.ipynb; counts only; M2 not ticked):
- Headline, `metrics.uc3m_match` (rule c revised; **post-hoc caveat applies**: the rule was chosen after the fast-plate-ocr diagnostic, so this score is not independent of it):

| Set | Plates | uc3m_match | Rate | Secondary: wildcard-only (original rule) | Rate |
|---|---|---|---|---|---|
| UC3M all | 2,547 | 1,313 | 0.5155 | 29 | 0.0114 |
| UC3M authors' test | 491 | 254 | 0.5173 | 9 | 0.0183 |

- The wildcard-only numbers are a labelled secondary: a length-mismatch artifact, not reading accuracy. They are not to be reported as the reading result.
- Not comparable with the US exact match (masked characters, wildcard or skip accepted). One run, one engine; EasyOCR and PaddleOCR on UC3M not run yet.

2026-12-17 (M2-2, EasyOCR and PaddleOCR on the UC3M crops under the revised rule (c); Colab CPU, notebooks/10_eval_easyocr.ipynb and notebooks/11_eval_paddleocr.ipynb, runs resumed across sessions; counts only; M2 not ticked):
- Headline, `metrics.uc3m_match` (rule c revised 2026-12-16). **Post-hoc caveat applies:** the rule was chosen after the fast-plate-ocr diagnostic, so the fast-plate-ocr score is not independent of it; it was fixed before the EasyOCR and PaddleOCR runs and was not changed after their scores. Box-joining rule and engine settings as declared for the US crops.

| Engine | Set | Plates | uc3m_match | Rate | Empty predictions | Secondary: wildcard-only (original rule) | Rate |
|---|---|---|---|---|---|---|---|
| PaddleOCR | UC3M all | 2,547 | 1,495 | 0.5870 | 63 | 0 | 0.0000 |
| PaddleOCR | UC3M authors' test | 491 | 292 | 0.5947 | 9 | 0 | 0.0000 |
| EasyOCR | UC3M all | 2,547 | 439 | 0.1724 | 98 | 99 | 0.0389 |
| EasyOCR | UC3M authors' test | 491 | 78 | 0.1589 | 17 | 15 | 0.0305 |

- For comparison, fast-plate-ocr (entry above): 1,313 of 2,547 (0.5155) all, 254 of 491 (0.5173) authors' test. One run per engine; no confidence intervals; not compared statistically. Not comparable with the US exact match (masked characters, wildcard or skip accepted).
- OCR time per plate on UC3M crops:

| Engine | Median | IQR | Max | Total |
|---|---|---|---|---|
| PaddleOCR | 2,162 ms | 1,315-3,581 ms | 179,788 ms | 8,936 s |
| EasyOCR | 2,458 ms | 1,070-4,546 ms | 119,029 ms | 10,627 s |

- **Timing caveat:** the runs were resumed across Colab sessions, so the timings mix sessions; they are not a clean latency measurement. The two max values are probably interruptions; the cause is unexplained and no cause is claimed.
- Notebooks 10 and 11 were committed with outputs stripped; a clean Restart & Run All is not claimed for either.

2026-12-17 (M2-2b, preprocessing declaration; author's decision, before any preprocessed score; no code, no score):
- Settings, order, variants and sets are fixed in the Evaluation section (Reader preprocessing). This closes the "not yet declared" items and the 5- and 6-point polygon fallback listed as open on 2026-12-16.
- **Changes from the 2026-12-16 wording:** (1) CLAHE and sharpening are now also run on the US 129 crops (previously UC3M only); perspective stays UC3M only. (2) The UC3M set is the authors' test split, 491 plates, not also all 2,547 plates. Neither change was made after seeing any preprocessed score.
- Perspective with the label polygon is an upper bound, not a deployable result (unchanged).

2026-12-17 (M2-2b, declaration extended and polygon source; author's decision, before any preprocessed score; no score):
- Two UC3M variants added to control the crop margin: `tight` (polygon bounding rectangle, no margin, no warp) and `tight+both` (tight, then CLAHE, then sharpening). UC3M now has 8 variants, US stays at 4. Reason: `perspective` has no margin and `none` has 10%, so `perspective` vs `none` mixes margin and warp. `perspective` vs `tight` and `perspective+both` vs `tight+both` isolate the warp.
- Polygon source: `uc3m_labels.csv` and `uc3m_yolo.tar` hold only boxes, so the 4-to-6-point polygons of the authors' test split are read from the JSONs in `UC3M-LP.zip` by `python -m alpr.uc3m polygons ZIP LABELS_CSV OUT_CSV` (`uc3m.polygons`, tested). It checks plate count per image, image size, and that each polygon's bounding rectangle equals the labels-file box within 1e-5. Output on Drive (`reports/m2/uc3m_test_polygons.csv`, 491 rows, numbers only, no plate text, never committed). MD5: `c5190a97a829f9e5ada099c832da1448` (the notebooks assert it).

2026-12-17 (M2-2b, fallback crop changed; author's decision, before any preprocessed score; no code run on real data, no score):
- In the perspective variants, polygons that are not 4 points (5 and 6 points) and degenerate 4-point polygons now fall back to the `tight` crop (polygon bounding rectangle, no margin, no warp), not to the ordinary margin crop. Reason: the fallback plates then have the same no-margin crop as the warped ones, so `perspective` vs `tight` (and `perspective+both` vs `tight+both`) differ only on the warped plates. This replaces the fallback in the 2026-12-17 declaration entries above.
- Code: `preprocess.perspective_crop` returns the `fallback` array it is given with a reason; the notebooks pass the tight crop. The function and its tests are unchanged (the docstring names the tight crop).

2026-12-19 (M2-2b, UC3M results for all three engines and 8 variants; Colab CPU, notebooks/12_preproc_fastplate.ipynb, 13_preproc_easyocr.ipynb, 14_preproc_paddleocr.ipynb; counts only; M2-2b not ticked, US results follow in a separate entry):
- Set: UC3M authors' test split, 491 plates. Metric: `metrics.uc3m_match` (rule c revised; the post-hoc caveat applies). Exact counts correct, empty predictions in brackets. Variants as declared in the Evaluation section.

| Variant | fast-plate-ocr | EasyOCR | PaddleOCR |
|---|---|---|---|
| none | 254 (0) | 78 (17) | 292 (9) |
| clahe | 225 (0) | 71 (9) | 329 (4) |
| sharpen | 241 (0) | 70 (20) | 330 (14) |
| both | 214 (0) | 78 (10) | 347 (8) |
| tight | 260 (0) | 71 (23) | 333 (9) |
| tight+both | 266 (5) | 82 (20) | 378 (9) |
| perspective | 271 (3) | 129 (19) | 392 (7) |
| perspective+both | 261 (10) | 131 (21) | 403 (9) |

- Secondary, wildcard-only counts (none, clahe, sharpen, both, tight, tight+both, perspective, perspective+both): fast-plate-ocr 9, 3, 7, 2, 6, 2, 3, 0; EasyOCR 15, 19, 13, 17, 15, 14, 35, 46; PaddleOCR 0, 2, 0, 1, 2, 1, 2, 0.
- Perspective fallback reasons (same for `perspective` and `perspective+both`, all three engines): warped 465, not_4_points 24, degenerate 2. The 26 fallbacks use the tight crop.
- OCR time per plate, median, `none` / `perspective+both`: fast-plate-ocr 53 / 53 ms; EasyOCR 2,214 / 1,142 ms; PaddleOCR 2,232 / 1,088 ms. Total OCR time for `none`: fast-plate-ocr 30 s, EasyOCR 1,911 s, PaddleOCR 1,800 s. Max values (up to 67 s) are unexplained; no cause is claimed.
- **Timing caveat:** fast-plate-ocr and EasyOCR ran in one session. PaddleOCR was resumed across sessions (1,643 of 3,928 rows existed), so its timings mix sessions; they are not a clean latency measurement.
- Notes:
  - The control (`none`) reproduces the earlier UC3M authors-test scores for all three engines (254, 78, 292).
  - Perspective crops use the labelled corners, so they are an upper bound, not deployable.
  - `tight` vs `none` isolates the margin; `perspective` vs `tight` and `perspective+both` vs `tight+both` isolate the warp.
  - Single runs, no confidence intervals; differences are not tested statistically.
- Notebooks 12, 13 and 14 are committed with outputs stripped; a clean Restart & Run All is not claimed for any of them.

2026-12-19 (M2-2b, US crop results for all three engines and 4 variants; Colab, rescored from the saved predictions by notebooks/16_rescore_preproc.ipynb; counts, rates and times only; M2-2b ticked):
- Set: the US 129 crops (65 confirmed, 86 confirmed plus guess). Scoring: `metrics.score_us`, exact match and micro CER as declared. Cells: confirmed exact count (rate, CER) / confirmed-plus-guess exact count / empty predictions of 129 / OCR median ms per crop.

| Variant | fast-plate-ocr | EasyOCR | PaddleOCR |
|---|---|---|---|
| none | 58 (0.8923, 0.0275) / 74 / 22 / 52 | 10 (0.1538, 0.5025) / 11 / 45 / 122 | 50 (0.7692, 0.0825) / 60 / 23 / 490 |
| clahe | 58 (0.8923, 0.0400) / 69 / 23 / 52 | 8 (0.1231, 0.5175) / 9 / 44 / 116 | 48 (0.7385, 0.1350) / 55 / 29 / 509 |
| sharpen | 56 (0.8615, 0.0375) / 72 / 20 / 52 | 12 (0.1846, 0.4800) / 13 / 43 / 115 | 48 (0.7385, 0.1150) / 57 / 30 / 486 |
| both | 57 (0.8769, 0.0325) / 67 / 23 / 51 | 4 (0.0615, 0.5125) / 5 / 41 / 120 | 44 (0.6769, 0.1825) / 48 / 36 / 484 |

- The `none` controls reproduce the earlier US exact counts and empty predictions for all three engines. The fast-plate-ocr and PaddleOCR CERs also match the earlier runs exactly. The EasyOCR CER differs slightly from the earlier run (confirmed 0.5025 vs 0.5000, confirmed without partial 0.5000 vs 0.4974, confirmed plus guess 0.5574 vs 0.5537); the cause is unexplained and none is claimed.
- Perspective fallback reasons (UC3M, notebook 16): identical across the three engines and both perspective variants.
- Source and timing: notebook 16 is the rescore source. The US timings come from the original runs of notebooks 12-14 (saved in the prediction CSVs), single runs, not repeated; PaddleOCR was resumed across sessions, so its timings mix sessions (see the UC3M entry above).
- Single runs, no confidence intervals; differences are not tested statistically. US plates are the 65 confirmed labels (AI-proposed, human-verified; see Known limits).
- Notebook 16 was run once, top to bottom, on a fresh Colab runtime, and is committed with outputs stripped. No clean run is claimed for notebooks 12-14.

2026-12-20 (M3-1, margin declared by the author, before the small run; no small-model score exists):
- Rule: `yolov8s.pt` is trained with the same settings as the nano run (notebook 15: imgsz 640, 30 epochs, batch 32, patience 0, seed 0, default augmentation, workers 2, cache disk). Both `best.pt` files are scored on the CCPD validation split (997 images) with the same call (conf 0.001, iou 0.6, imgsz 640). Small replaces nano only if its mAP50-95 is **at least 0.01 higher** than nano's 0.8760 (that is, 0.8860 or more); otherwise nano stays. The US validation (92 images) may be reported but does not decide. Test sets are not used.
- CPU latency of both models is reported with the decision (Colab CPU, CPU model and core count printed, several repeats, median and spread, as in the M2 latency rule). Latency is reported, not part of the margin.
- Order: nano's CCPD validation score (0.8760) was already known when this margin was written; the small run has not started. The nano test-set evaluation (notebook 17) has not been run.

2026-12-20 (M3, stage 1 nano detector trained on CCPD; Colab T4, notebooks/15_train_ccpd_nano.ipynb; numbers only; M3 ticked, M3-1 not):
- Settings: `yolov8n.pt` (COCO), imgsz 640, 30 epochs, batch 32, patience 0, seed 0, Ultralytics default augmentation, workers 2, cache disk, AMP; Ultralytics 8.4.250, Tesla T4, 2.52 h total (about 5 min per epoch). Ultralytics chose optimizer auto = AdamW with lr 0.002 (the `lr0=0.01` default is not used). Data: `ccpd_yolo.tar` (train 16,556, val 997; held-out 300 not used).
- Weights: `best.pt` MD5 66121d77e129e559240a229480e4d3b0, on Drive at `MyDrive/alpr/runs/ccpd_nano/weights` (never in the repo). Size: 3.14 M parameters, 8.7 GFLOPs at 640 (unfused model).
- Training curve (validation, per epoch): mAP50-95 0.7622 at epoch 1, 0.8777 at epoch 30 (best epoch 30); mAP50 above 0.99 from epoch 2.
- Scores of `best.pt` (conf 0.001, iou 0.6, imgsz 640, batch 32, GPU):

| Split | Images | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|
| CCPD val | 997 | 0.9997 | 0.8760 | 0.9989 | 1.0000 |
| CCPD train | 16,556 | 0.9895 | 0.8821 | 0.9976 | 0.9987 |

- Speed: 2.6 ms inference per image (val split) and 2.4 ms (train split) on the T4 as printed by Ultralytics. This is a GPU figure, not a CPU figure; no CPU latency has been measured for this model.
- Caveats: train and val come from the same collection (CCPD, re-split by plate and dHash bundle, M1b-1), so these scores say nothing about other domains; the held-out CCPD, US and UC3M sets are not scored here. Single run, one seed, no confidence intervals. The train-split score is reported as training accuracy (for the gap against held-out later); no cause is claimed for how it compares with val. The val score here (0.8760) differs from the epoch-30 value in `results.csv` (0.8777); no cause is claimed.
- Run provenance: training ran in an earlier session; these scores come from one top-to-bottom run of the notebook on a fresh GPU runtime in which the finished-run guard skipped training. No clean Restart & Run All that includes training is claimed. The notebook is committed with outputs stripped.
- M3-1 (nano vs small) is not done: the margin is still not declared, and the small run has not started.

2026-12-20 (nano detector on the four frozen test sets, settings declared before any test score; notebooks/17_eval_detector_ccpd_nano.ipynb; run on Colab, results in the next entry):
- Same code path and settings as M2-1 (notebook 08 helpers copied): `model.val`, imgsz 640, conf 0.001, iou 0.6, seed 0, batch 1, device cpu; US test 105, CCPD held-out 300, UC3M authors' 395, UC3M all 1,975, each scored once (JSON per set under `reports/m3/` on Drive; a finished set is skipped). CPU runtime; no GPU.
- Known differences from the baseline run: Ultralytics 8.4.250 (pinned; the baseline was scored on 8.4.214), nano `best.pt` MD5 66121d77e129e559240a229480e4d3b0. The Colab CPU model and speed are printed and may differ from the baseline's.

2026-12-20 (CCPD-only nano detector (stage 1, `best.pt` MD5 66121d77e129e559240a229480e4d3b0) on the four frozen test sets; notebooks/17_eval_detector_ccpd_nano.ipynb, run once on Colab CPU; numbers only, no cause claimed):
- Settings: `model.val`, imgsz 640, conf 0.001, iou 0.6, seed 0, batch 1, device cpu; Ultralytics 8.4.250, torch 2.14.1+cpu, Colab CPU AMD EPYC 7B12, 2 cores. Each set scored once; frozen manifests checked by the notebook; JSON per set on Drive at `reports/m3/ccpd_nano_<set>_imgsz640.json`. The margin for M3-1 was declared before this run (commit 15afc20).
- Nano vs baseline A (M2-1 numbers; A was scored on Ultralytics 8.4.214, Colab CPU Intel Xeon 2.20 GHz, so the times are not comparable):

| Set | Images / plates | Model | mAP50 | mAP50-95 | Precision | Recall | val time |
|---|---|---|---|---|---|---|---|
| US test | 105 / 129 | nano (CCPD only) | 0.6941 | 0.4117 | 0.8935 | 0.5969 | 23 s |
| | | baseline A | 0.8245 | 0.5248 | 0.9554 | 0.7674 | 66 s |
| CCPD held-out | 300 / 300 | nano (CCPD only) | 0.9955 | 0.8687 | 0.9930 | 0.9967 | 31 s |
| | | baseline A | 0.8910 | 0.5742 | 0.9655 | 0.8403 | 119 s |
| UC3M authors' test | 395 / 491 | nano (CCPD only) | 0.7762 | 0.3259 | 0.8971 | 0.6701 | 89 s |
| | | baseline A | 0.8928 | 0.4495 | 0.9608 | 0.8208 | 255 s |
| UC3M all | 1,975 / 2,547 | nano (CCPD only) | 0.7340 | 0.3044 | 0.8623 | 0.6470 | 476 s |
| | | baseline A | 0.8580 | 0.4192 | 0.9238 | 0.8142 | 1,334 s |

- Differences, nano minus baseline A (mAP50 / mAP50-95 / recall): US -0.1304 / -0.1131 / -0.1705; CCPD held-out +0.1045 / +0.2945 / +0.1564; UC3M authors' test -0.1166 / -0.1236 / -0.1507; UC3M all -0.1240 / -0.1148 / -0.1672.
- In-domain gap of the nano detector, mAP50-95 (mAP50 in brackets): CCPD train 0.8821 (0.9895), CCPD val 0.8760 (0.9997), CCPD held-out 0.8687 (0.9955). The train and val numbers are from the M3 entry (GPU, batch 32); the held-out number is from this run (CPU, batch 1). Whether that difference in device and batch matters has not been measured.
- Caveats: single runs, one seed, no confidence intervals. The US test is small (105 photos, 129 plates) and mixes regions (US, UK, German, Australian, Dubai, Thai plates seen while labelling), so its numbers are noisy. Baseline A was trained on European and Indian plate sets and may have seen our test images (unverifiable; it can only inflate its score, Baseline rule). The Ultralytics version differs between the two runs (8.4.250 vs 8.4.214), as do the Colab CPU and the torch build. The CCPD held-out is from the same collection as the nano's training data, so that row is in-domain; the US and UC3M rows are out-of-domain for it. The 300 CCPD held-out images are stratified by label (about 37 per label).
- Not done here: OCR, the pipeline, M3-1 (small not trained), stage 2.

2026-12-20 (M4 design and M4-1 sweep space; author's decisions, before any stage-2 run or score; no code, no score):
- Decisions: (1) the UC3M-LP authors' train split, minus the 151-image exclusion list, is used for the EU side; the licence conflict stays open and published weights are chosen at deploy time. (2) M4 runs on nano first; M3-1 (small) follows M4 as a comparison, and stage 2 is retrained on small only if small passes the margin of 2026-12-20 and time allows. (3) Two base runs first, then a 2x2 sweep (`lr0` x `freeze`) on detector (4) only with the base case as one trial, then one rerun of (3) with the winning setting. (4) Identical data for (3) and (4), no CCPD replay. (5) A new `src/alpr` module builds the UC3M validation slice and the stage-2 tar, with tests. (6) Seed 0 only.
- The full design and the sweep space are under M4 and M4-1 in the checklist.
- Consequences recorded: UC3M all (1,975) is not held-out for the UC3M-trained models, so only the authors' 395 is reported for them (rule (b)); the sweep selects on a small validation set (92 US images plus about 143 UC3M images), so differences between trials may be noise.

2026-12-20 (M4, stage-2 data built; numbers only, no names; notebooks/17b_build_stage2_data.ipynb run by the author on Colab CPU):
- `archives/stage2_yolo.tar` MD5 364a47752c340e885e2bac64064f62ea (3,515.2 MB) and `archives/stage2_yolo.tar.split.csv` MD5 69154ff9a79a46c19ce19565c91c6a9b are on Drive. US train 3,373, US val 92, UC3M excluded 151, UC3M train 1,286, UC3M val 143 (126 groups of 1,273; none on both sides). Folders: train 4,659, val_us 92, val_uc3m 143. UC3M names are 5-digit ids. The notebook's asserts on counts, pairing, no test member and group sides passed.
- The UC3M validation slice is 143 of 1,429 images (10.0%), the most the target allowed.

2026-12-20 (M4 platform; author's decisions, before any stage-2 run; notebooks 18 and 19 edited, not run):
- Training may run on Kaggle because the Colab GPU quota is used up. (1) The stage-2 tar and the CCPD tar are hosted as private Kaggle datasets (a third-party service; private, as on Drive). (2) They are uploaded as `.bin` files (same bytes); the notebook stops if it finds an extracted tree instead of the file. (3) The CCPD tar dataset is included, for the optional CCPD validation cell. (4) An earlier run's output attached as an input is restored by the notebook (resume or reuse).
- The declared M4 settings and the sweep space are unchanged; the platform and the GPU name are recorded per run. The caveat on different hardware and environment between stage 1 and stage 2 is in the M4 design block.

2026-12-21 (M4, `cache` changed for notebooks 18 and 19; author's decision):
- `cache='disk'` becomes `cache=False`, because of the Kaggle disk limit. It is meant to change speed only; no run compares the two.
- Both base runs below used `cache=False`; the notebooks committed at that time still had `CACHE = 'disk'`. This entry was written after the runs.

2026-12-21 (M4, base runs of detectors (4) and (3); validation only; numbers only; M4 not ticked):
- Both runs: Kaggle, Tesla T4, Python 3.13.16, torch 2.11.0+cu130, Ultralytics 8.4.250, `cache=False`, base case (`lr0` 0.002, `freeze` 0), seed 0.

| Run | Detector | Start weights | Time | Best epoch (value in the log) | `best.pt` MD5 |
|---|---|---|---|---|---|
| 1 | (4) `ccpd_then_useu` | `ccpd_nano` `best.pt` | 1.68 h | 31 (0.7068) | 903d4338732cb4d71e844640240abd60 |
| 2 | (3) `us_eu_only` | COCO `yolov8n.pt` | 1.71 h | 37 (0.7193) | 7d78697367f6e034a939daa913a016cb |

- Scores of `best.pt` (conf 0.001, iou 0.6, imgsz 640, batch 32):

| Split | Photos / plates | Detector | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| val_us | 92 / 104 | (4) | 0.8919 | 0.5353 | 0.8867 | 0.8750 |
| | | (3) | 0.8893 | 0.5538 | 0.8939 | 0.8910 |
| val_uc3m | 143 / 183 | (4) | 0.9439 | 0.7911 | 0.9821 | 0.9003 |
| | | (3) | 0.9606 | 0.7942 | 0.9691 | 0.9180 |
| val_all | 235 / 287 | (4) | 0.9309 | 0.7056 | 0.9309 | 0.8917 |
| | | (3) | 0.9400 | 0.7166 | 0.9448 | 0.8939 |
| val_ccpd | 997 photos | (4) | 0.9568 | 0.6192 | 0.9411 | 0.9302 |
| | | (3) | 0.9104 | 0.5657 | 0.9507 | 0.8736 |

- For reference, stage-1 `ccpd_nano` on CCPD validation: mAP50-95 0.8760, recall 1.0000.
- Caveats: single run each; epoch-to-epoch noise is about 0.02 on the 235-photo validation set; the US validation set is small; validation gaps between the two detectors are not test results. The CCPD-vs-no-CCPD comparison is decided on the frozen test sets after the sweep. The sweep space stays as declared (detector (4) only).

2026-12-21 (M4-1, sweep reduced; author's decision, written before any further run; a change from the earlier declared plan, not a post-hoc selection):
- Reason: time.
- Earlier plan (declared 2026-12-20): 4 trials on detector (4), `lr0` {0.002, 0.0005} x `freeze` {0, 10}, then a rerun of (3) with the winning setting.
- Now: the base case (already run) plus one trial on (4), `lr0` 0.0005, `freeze` 0, run `ccpd_then_useu_lr0.0005_fr0`. Not run: (`lr0` 0.002, `freeze` 10), (`lr0` 0.0005, `freeze` 10) and the rerun of (3).
- The change was made after the validation scores of the two base runs were known and before any trial score.
- The ablation pair for the CCPD question stays the two base runs, (3) and (4), with identical settings.
- Winner rule unchanged: the highest mAP50-95 on the combined validation set at the best epoch; a tie to four decimals goes to the base case.
- If the trial wins, it is reported and test-scored as an extra model, "detector 4, tuned"; (3) is not retrained, so the tuned model has no US/EU-only counterpart at the same setting.

2026-12-21 (M4-1, run 3: the one sweep trial on detector (4); validation only; numbers only; M4 not ticked):
- Run `ccpd_then_useu_lr0.0005_fr0`: Kaggle, Tesla T4, 1.67 h, best epoch 30 (0.6827 in the log), `best.pt` MD5 1dbc014dbf620221da97bbbe78ab343e.
- Scores of `best.pt`:

| Split | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| val_us | 0.8669 | 0.5065 | 0.8870 | 0.8303 |
| val_uc3m | 0.9474 | 0.7608 | 0.9738 | 0.9016 |
| val_all | 0.9248 | 0.6790 | 0.9103 | 0.8711 |
| val_ccpd | 0.9659 | 0.6415 | 0.9619 | 0.9448 |

- Winner rule (highest combined-validation mAP50-95 at the best epoch, a tie goes to the base case): base 0.7068 vs trial 0.6827 (values in the logs). The base run `ccpd_then_useu` stays detector (4); the trial is not test-scored.
- Caveats: single run; epoch-to-epoch noise is about 0.02; small validation set.

2026-12-22 (M4, the two final detectors on the frozen test sets; notebooks/20_eval_detectors_stage2.ipynb, Colab CPU, one run, each detector and set scored once; numbers only, no cause claimed; M4 not ticked):
- Settings: `model.val`, imgsz 640, conf 0.001, iou 0.6, seed 0, batch 1, device cpu; Ultralytics 8.4.250, torch 2.14.1+cpu, Colab CPU Intel Xeon 2.20 GHz, 2 cores; weights MD5s as in the Final detectors table; frozen manifests checked by the notebook; JSON per detector and set on Drive at `reports/m4/<detector>_<set>_imgsz640.json`. UC3M all (1,975) is not scored (these detectors trained on UC3M train images). The numbers for baseline A (M2-1) and the CCPD-only nano (M3, 2026-12-20) are copied from the entries above; they were scored on other Colab CPUs and, for A, Ultralytics 8.4.214, so the times are not comparable.

| Set | Images / plates | Model | mAP50 | mAP50-95 | Precision | Recall | val time |
|---|---|---|---|---|---|---|---|
| US test | 105 / 129 | (3) us_eu_only | 0.9082 | 0.6912 | 0.9399 | 0.8492 | 37 s |
| | | (4) ccpd_then_useu | 0.9008 | 0.6592 | 0.9390 | 0.8605 | 29 s |
| | | nano (CCPD only) | 0.6941 | 0.4117 | 0.8935 | 0.5969 | 23 s |
| | | baseline A | 0.8245 | 0.5248 | 0.9554 | 0.7674 | 66 s |
| CCPD held-out | 300 / 300 | (3) us_eu_only | 0.8964 | 0.5491 | 0.9452 | 0.8617 | 52 s |
| | | (4) ccpd_then_useu | 0.9635 | 0.6013 | 0.9469 | 0.9367 | 52 s |
| | | nano (CCPD only) | 0.9955 | 0.8687 | 0.9930 | 0.9967 | 31 s |
| | | baseline A | 0.8910 | 0.5742 | 0.9655 | 0.8403 | 119 s |
| UC3M authors' test | 395 / 491 | (3) us_eu_only | 0.9853 | 0.8188 | 0.9862 | 0.9674 | 158 s |
| | | (4) ccpd_then_useu | 0.9786 | 0.8106 | 0.9651 | 0.9575 | 158 s |
| | | nano (CCPD only) | 0.7762 | 0.3259 | 0.8971 | 0.6701 | 89 s |
| | | baseline A | 0.8928 | 0.4495 | 0.9608 | 0.8208 | 255 s |

- Mixed stage-2 train split (all 4,659 photos, 72% US / 28% UC3M; same settings; not a test set): (3) mAP50 0.9446, mAP50-95 0.7171, P 0.9589, R 0.9210, 1,249 s; (4) 0.9157 / 0.6635 / 0.9437 / 0.8810, 1,234 s. These mixed numbers must not be compared with any single test set; the train-gap cell of notebook 20 scores the train photos by source (`us_` and `uc3m_` files) and compares US train with US test and UC3M train with UC3M test. Those per-source numbers are not yet recorded.
- Caveats: single run per detector and set, one seed, no confidence intervals. The US test is small (105 photos, 129 plates) and mixes regions. Baseline A may have seen our test images (unverifiable; it can only inflate its score). The UC3M authors' split shares vehicles between train and test (M1b-7: 86 of the 395 test images share a plate with 127 train images; the 151 matching train images were excluded from stage-2 training), so the UC3M scores are closer to in-domain than the US and CCPD scores. (3) vs (4) on the US and UC3M test sets: the differences are within noise, so CCPD pretraining shows no gain there. On CCPD held-out, (4) keeps more CCPD skill than (3) but far less than the CCPD-only nano. The notebook was not run clean (Restart & Run All) for this entry.

2026-12-22 (decision: M5 pipeline detector; author's decision):
- The pipeline detector for M5 is (3) `us_eu_only` (`best.pt` MD5 7d78697367f6e034a939daa913a016cb).
- Chosen on validation, not on the test scores above: val_all mAP50-95 0.7166 for (3) vs 0.7056 for (4) (2026-12-21 entry; the gap is within the noted epoch-to-epoch noise). Not chosen on the test scores above.
- (4) `ccpd_then_useu` is reported as the CCPD-retention variant (higher CCPD held-out score than (3)); it is not used in M5.

2026-12-22 (M2-3 declared before any run; author's decisions; notebooks/21_eval_resolution.ipynb written, not run):
- Main test: baseline A (weights MD5 4e15fe9c09df4c3bd0e91c02c3ff18bf, HF commit 4ae32c182f083f1a60c3a8c1a19ad82b2674eea3) on the UC3M authors' test split only (395 photos, 491 plates), at imgsz 640, 960 and 1280. CPU (Colab, no GPU), `model.val` with the M2-1 settings (conf 0.001, iou 0.6, seed 0, batch 1, device cpu). UC3M all (1,975) is not run (time; this replaces "authors' 395 and all 1,975" in the M2-3 line).
- The 640 run is repeated on Ultralytics 8.4.250 (M2-1 used 8.4.214), so that the three sizes share one version. Both 640 numbers are reported; the M2-1 numbers are not replaced.
- Extra, labelled as an extra and not part of the declared test: detector (3) `us_eu_only` (MD5 7d78697367f6e034a939daa913a016cb) on the same 395 at the same three sizes. (3) trained on UC3M train images and at imgsz 640, so this is not a zero-shot resolution test and is not comparable with A. Its 640 number is the notebook 20 score (read from its JSON, not rescored); only 960 and 1280 are new.
- All sizes are reported for each detector. No size is selected from these scores, and nothing is tuned on them. M5 runs detector (3) at imgsz 640 whatever these results show.
- One run per detector and size, one seed, no confidence intervals. Val time includes decoding the images (up to 9,248 px per side), so it does not scale with the square of imgsz.
- JSON per detector and size on Drive at `reports/m2/res_<detector>_imgsz<size>.json`; an existing JSON is skipped, never deleted to rerun.

2026-12-22 (M5-1 declared before any pipeline score; author's decisions; notebooks/22_pipeline_fastplate.ipynb and 22b_pipeline_paddle.ipynb written, not run):
- Main pipeline: detector (3) `us_eu_only` at imgsz 640, NMS iou 0.6, conf from rule (c) below; crop = the predicted box plus a 10% margin per side (`uslabels.crop_box`, as the M2-2 crops); reader fast-plate-ocr 1.1.0 `cct-s-v2-global-model`, ONNX on CPU, no preprocessing. Version check (2026-12-22): the package source of 1.1.0 was read (`LicensePlateRecognizer(model_name)`, `run_one(RGB array).plate`, `config.image_color_mode`, `model.get_providers()`, extra `onnx`); 1.1.0 is the latest PyPI release (2026-03-14). Notebook 09 installed it unpinned and did not record the version (the number is only in a code comment), so 'the same version as M2-2' is an inference from the release date; notebook 22 pins 1.1.0 and prints and asserts it.
- Why this reader: best exact match on the US crops (58 of 65 confirmed) at 52 to 76 ms per crop. PaddleOCR reads the UC3M authors' test best (292 of 491 against 254 for fast-plate-ocr, both `none`), but 1.1 to 2.2 s per plate breaks the 500 ms planning limit. **The reader was chosen looking at scores on the same US crops and UC3M test photos that M5 scores, so the M5 reading numbers are not independent of that choice. The fast-plate-ocr weights licence is unstated** (deploy only if clarified, see OCR).
- Optional second pipeline (notebook 22b, a separate notebook and a fresh process): the same detector and conf; reader PaddleOCR (M2-2 configuration: 3.7.0, `lang='en'`, orientation and unwarping off, `enable_mkldnn=False`, height-ratio join 0.5); crop = the predicted box, no margin (`tight`), then CLAHE, then sharpening (`tight+both`, settings as declared in M2-2b). Accuracy once; timing from that one pass (no repeats, so no spread). It is a reported extra, not the M5 pipeline.
- Sets: US test (105 photos, 129 plates; the main score is the 65 confirmed plates, the other `score_us` groups are secondary) and the UC3M authors' test (395 photos, 491 plates; rule (c), revised). CCPD held-out is dropped from M5 (detector-level scores only). This amends M5-1.
- Matching: a predicted box matches a labelled plate if IoU >= 0.5 (pixel boxes), greedy by confidence, each labelled plate at most once. A labelled plate with no match gets an empty prediction and counts as wrong. Unmatched predictions are counted as false positives, not scored for text. All labelled plates take part in the matching, including those not scored for text.
- Reported: plates matched of all labelled plates and false positives (total and per image); end-to-end exact match (US: `metrics.score_us` groups; UC3M: `metrics.uc3m_match`, wildcard-only as a labelled secondary); the same on matched plates only; the M2-2 ground-truth-crop scores for reference.
- (c) Confidence threshold: detector (3) at conf 0.001, iou 0.6, imgsz 640 on val_all (US validation 92 + UC3M validation slice 143 = 235 photos, 287 plates); thresholds 0.01 to 0.99 in steps of 0.01 (filtering the 0.001 output equals running at that conf); plates matched at IoU >= 0.5 as above, pooled over the 235 photos; F1 = 2TP / (2TP + FP + FN); the threshold with the highest F1 is used, a tie goes to the higher conf. Chosen before any pipeline score (the notebook writes it to `reports/m5/conf_selection.json` and the pipeline cell reads it). No test image is used. The same photos picked `best.pt` (best epoch by fitness), so the threshold is chosen on data that has already been used for selection.
- (d) Timing: Colab CPU runtime (the CPU model, cores, thread counts and library versions are printed and saved), batch 1, `time.perf_counter` per stage: load (`cv2.imread`), detect (the whole `predict` call; Ultralytics' preprocess, inference and postprocess times are saved too), crop (crop and any preprocessing; for PaddleOCR also writing the PNG it reads, shown as its own item), read (engine call). 3 warm-up photos before timing, not counted. Notebook 22: 5 passes over each set, interleaved (pass 1 on US, pass 1 on UC3M, pass 2 on US, and so on); for each pass after the first, the number of labelled plates whose text differs from pass 1 and the number of photos whose number of detections differs are recorded (`reports/m5/<pipeline>_pass_diffs.json`) and the run continues; scores come from pass 1 (amended 2026-12-22, before any run: the first declaration asked the notebook to stop on any difference). Reported per set: median and 95th percentile across photos of the per-photo median over the passes, the spread (min to max) of the 5 pass medians, the reader time per crop, and the total per photo with and without load, against the 500 ms planning limit. Reported, not tuned. PaddleOCR runs in its own notebook, so in a fresh process.
- Caveats for the timing: the Colab CPU is not the Hugging Face Space CPU, and run-to-run speed has varied about 2x on Colab; a resumed run mixes sessions (the notebook records which JSON files it found already there). Decoding the UC3M photos (up to 9,248 px per side) is large and is shown apart.

2026-12-22 (M2-3 results: detector resolution on the UC3M authors' test; notebooks/21_eval_resolution.ipynb, Colab CPU, one run per detector and size; numbers only, no cause claimed):
- Settings as declared: `model.val`, conf 0.001, iou 0.6, seed 0, batch 1, device cpu; Ultralytics 8.4.250, torch 2.14.1+cpu, Colab CPU Intel Xeon 2.20 GHz, 2 cores; UC3M authors' test 395 photos / 491 plates; images checked against the frozen manifest; weights MD5s as declared. JSON per run on Drive at `reports/m2/res_<detector>_imgsz<size>.json`; the (3) 640 row is the notebook 20 JSON, not rescored. The notebook was executed once on Colab, cells in order (execution counts 1 to 9); outputs are stripped in the repo.

| Model | imgsz | mAP50 | mAP50-95 | Precision | Recall | val time |
|---|---|---|---|---|---|---|
| baseline A, M2-1 reference (8.4.214) | 640 | 0.8928 | 0.4495 | 0.9608 | 0.8208 | 255 s |
| baseline A (8.4.250 control) | 640 | 0.8889 | 0.4493 | 0.9608 | 0.8208 | 324 s |
| baseline A | 960 | 0.9076 | 0.4497 | 0.9281 | 0.8933 | 577 s |
| baseline A | 1280 | 0.8884 | 0.4610 | 0.8960 | 0.8737 | 972 s |
| (3) us_eu_only [extra] | 640 | 0.9853 | 0.8188 | 0.9862 | 0.9674 | 158 s |
| (3) us_eu_only [extra] | 960 | 0.9932 | 0.8469 | 0.9678 | 0.9808 | 254 s |
| (3) us_eu_only [extra] | 1280 | 0.9864 | 0.8418 | 0.9583 | 0.9796 | 394 s |

- All sizes are reported; none is selected. M5 stays at imgsz 640 as declared. The tar copy and MD5 check took 163 s (not in the val times).
- Caveats: single run per detector and size, one seed, no confidence intervals. The photos are up to 9,248 px per side, so 1280 still downsamples heavily. The 395 share vehicles with the photos (3) trained on (M1b-7 excluded 151 matching train images; matches below its rule were treated as chance, not proved), so the (3) rows are not a zero-shot test and are not comparable with A. The US and CCPD sets were not tested (no extra pixels in the source images). The 8.4.214 and 8.4.250 val times for A at 640 come from different Colab CPUs and library versions. UC3M all (1,975) was not run.
- M2-3 is not ticked: its checklist line says "only after M2-1 and M2-2", and M2-2 is not ticked (open: latency repeats, the clean rerun of notebook 09, clean runs for notebooks 10 and 11). The M2-3 scoring itself is complete.

2026-12-22 (M5-1 results: main pipeline, detector (3) `us_eu_only` at imgsz 640 + fast-plate-ocr 1.1.0 `cct-s-v2-global-model`, no preprocessing; notebooks/22_pipeline_fastplate.ipynb, Colab CPU, 5 interleaved passes; numbers only, no cause claimed):
- Environment (printed and saved in each pass JSON): CPU AMD EPYC 7B12, 2 cores, torch threads 1, Python 3.13.18, Ultralytics 8.4.250, torch 2.14.1+cpu, cv2 5.1.0, fast-plate-ocr 1.1.0, onnxruntime providers AzureExecutionProvider and CPUExecutionProvider (GPU not visible). Detector `best.pt` MD5 7d78697367f6e034a939daa913a016cb checked. Smoke cell passed.
- Confidence threshold (rule (c), chosen before any pipeline score; `reports/m5/conf_selection.json` on Drive): 0.41 (val_all 235 photos, 287 plates: P 0.9449, R 0.8955, F1 0.9195; for reference F1 at 0.40 0.9181, at 0.50 0.9114). The pass JSONs (with plate text; never in the repo) are on Drive under `reports/m5/`.
- Passes: 5, interleaved (US pass k, then UC3M pass k). Predictions identical across passes: 0 of 129 US plates and 0 of 491 UC3M plates differ from pass 1, and 0 photos have another number of detections. All scores below come from pass 1.

| Set | Labelled plates | Matched | Detections | False positives |
|---|---|---|---|---|
| US test, 105 photos | 129 | 108 (0.8372) | 116 | 8 (0.076 per photo) |
| UC3M authors' test, 395 photos | 491 | 477 (0.9715) | 497 | 20 (0.051 per photo) |

- US end-to-end reading (`metrics.score_us`; all labelled plates, then the plates the detector found only):

| Group | n | exact | CER | detected only: n | exact | CER |
|---|---|---|---|---|---|---|
| confirmed | 65 | 55 (0.8462) | 0.0600 | 62 | 55 (0.8871) | 0.0259 |
| confirmed_no_partial | 61 | 54 (0.8852) | 0.0445 | 59 | 54 (0.9153) | 0.0162 |
| confirmed_plus_guess | 86 | 71 (0.8256) | 0.0659 | 82 | 71 (0.8659) | 0.0275 |
| partial | 4 | 1 (0.2500) | 0.3889 | 3 | 1 (0.3333) | 0.2667 |

  Reference, ground-truth crops (M2-2, confirmed): 58 of 65 (0.8923).
- UC3M authors' test end-to-end (491 plates): headline `uc3m_match` (rule (c) revised) 253 (0.5153); wildcard-only (secondary) 4 (0.0081). Detected plates only: 253 of 477 (0.5304), 0 empty texts. Reference, ground-truth crops (M2-2, `none`): fast-plate-ocr 254 of 491 (0.5173), PaddleOCR 292 of 491 (0.5947).
- Timing, ms per photo, median (95th percentile) of the per-photo median over 5 passes:

| Set | load | detect | crop | read | total | total with load | pass medians of total |
|---|---|---|---|---|---|---|---|
| US | 0.9 (1.0) | 130.4 (135.5) | 0.1 (0.1) | 33.9 (68.9) | 165.6 (202.0) | 166.5 (203.1) | 164.4 to 167.0 |
| UC3M | 95.9 (254.2) | 99.3 (107.9) | 1.1 (4.8) | 34.3 (74.0) | 136.5 (181.0) | 258.1 (413.7; max 542.8) | 136.7 to 140.8 |

  Reader per crop, median (p95): US 33.8 (35.6), UC3M 34.1 (36.7). Photos at or under 500 ms: US 1.000 (with load 1.000); UC3M 1.000 without load, 0.987 with load. No PNG writing for this reader. No pass file was found from an earlier session.
- Caveats: one set of runs, one seed, no confidence intervals. The conf threshold was chosen on the validation photos that also selected `best.pt`. The UC3M authors' split shares vehicles between train and test (M1b-7), so the UC3M numbers are closer to in-domain. The reader was chosen looking at the same test photos (declaration above). The US answer key is AI-proposed, human-verified. The Colab CPU is not the Hugging Face Space CPU, and Colab speed varied about 2x between sessions (the five passes here ran in one session). The fast-plate-ocr weights licence is unstated.
- Not run: notebook 22b (the optional PaddleOCR pipeline).

2026-12-22 (M4, generalization gap by source; notebooks/20_eval_detectors_stage2.ipynb, train-gap cell; Colab CPU, Ultralytics 8.4.250, conf 0.001, iou 0.6, imgsz 640, batch 1, `model.val` (no augmentation); numbers only, no cause claimed):
- The stage-2 train photos are scored separately by source (`us_` files, `uc3m_` files) and each part is compared only with the test set of the same source. The earlier mixed-train numbers (4,659 photos) stay as recorded above, and the sentence there that per-source numbers are not yet recorded is superseded by this entry.
- mAP50-95 gap = train minus test; mAP50 gap likewise. Test numbers are from the 2026-12-22 test entry.

| Detector | Source | Train photos / plates | Train mAP50 | Train mAP50-95 | P | R | val time | Test mAP50 | Test mAP50-95 | Gap mAP50-95 | Gap mAP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| (3) us_eu_only | US train | 3,373 / 4,199 | 0.9313 | 0.6727 | 0.9611 | 0.9033 | 840 s | 0.9082 (US test) | 0.6912 | -0.0185 | +0.0231 |
| (4) ccpd_then_useu | US train | 3,373 / 4,199 | 0.8935 | 0.6024 | 0.9405 | 0.8504 | 816 s | 0.9008 (US test) | 0.6592 | -0.0568 | -0.0074 |
| (4) ccpd_then_useu | UC3M train | 1,286 / 1,587 | 0.9740 | 0.8116 | 0.9598 | 0.9636 | 516 s | 0.9786 (UC3M-395 test) | 0.8106 | +0.0010 | -0.0046 |
| (3) us_eu_only | UC3M train | 1,286 / 1,587 | 0.9794 | 0.8267 | 0.9705 | 0.9590 | 513 s | 0.9853 (UC3M-395 test) | 0.8188 | +0.0080 | -0.0059 |

- Caveats: single run, no confidence intervals. The UC3M authors' split shares vehicles between train and test (M1b-7), so the UC3M gaps say little about generalisation to new vehicles. The Roboflow US training folders contain augmented copies (a hypothesis for the negative US gaps, not verified). The US test is small (105 photos, 129 plates) and mixes regions.

2026-12-22 (M5-1 optional second pipeline, results: detector (3) `us_eu_only` at imgsz 640, conf 0.41 + tight crop + CLAHE + sharpening + PaddleOCR 3.7.0 (M2-2 configuration); notebooks/22b_pipeline_paddle.ipynb, Colab CPU, ONE pass; numbers only, no cause claimed):
- Environment printed by the notebook: CPU Intel Xeon @ 2.20GHz, 2 cores, torch threads 1, Python 3.13.18, Ultralytics 8.4.250, torch 2.14.1+cpu, cv2 4.10.0 (notebook 22 printed cv2 5.1.0), paddleocr 3.7.0; detector MD5 checked; conf 0.41 read from `conf_selection.json`; smoke cell passed. **The notebook reported 2 pass files found on Drive from an earlier session (`paddle_tight_both_us_..._pass1.json` and `..._uc3m_395_..._pass1.json`), so the numbers below were read from those files; the CPU printed above is that of the session that read them, and the timings may mix sessions (the `env` saved in each pass file was not read here).**
- Detection (same detector and conf as notebook 22): US test 105 photos: labelled plates 129, matched 108 (0.8372), detections 116, false positives 8 (0.076 per photo). UC3M authors' test 395 photos: labelled plates 491, matched 477 (0.9715), detections 497, false positives 20 (0.051 per photo).
- US end-to-end reading (`metrics.score_us`; all labelled plates, then detected plates only):

| Group | n | exact | CER | detected only: n | exact | CER |
|---|---|---|---|---|---|---|
| confirmed | 65 | 37 (0.5692) | 0.2650 | 62 | 37 (0.5968) | 0.2383 |
| confirmed_no_partial | 61 | 35 (0.5738) | 0.2565 | 59 | 35 (0.5932) | 0.2345 |
| confirmed_plus_guess | 86 | 43 (0.5000) | 0.3315 | 82 | 43 (0.5244) | 0.3039 |
| partial | 4 | 2 (0.5000) | 0.4444 | 3 | 2 (0.6667) | 0.3333 |

- UC3M authors' test end-to-end (491 plates): headline `uc3m_match` (rule (c) revised) 368 (0.7495); wildcard-only (secondary) 1 (0.0020). Detected plates only: 368 of 477 (0.7715), 11 empty texts among detected.
- Comparison, same photos, same detector and conf (numbers copied from the entries above):

| Reader | US confirmed exact (of 65) | UC3M exact (of 491) | median total per photo, US / UC3M (ms) |
|---|---|---|---|
| fast-plate-ocr, `none` crop, end to end (notebook 22) | 55 | 253 | 165.6 / 136.5 |
| PaddleOCR, tight + CLAHE + sharpening, end to end (this entry) | 37 | 368 | 555.8 / 1,987.8 |
| PaddleOCR, `tight+both` on labelled tight crops (M2-2b, UC3M only) | not run on US | 378 | not comparable |

- Timing, ms per photo, median (95th percentile), one pass, no spread; the PNG write is counted in the total:

| Set | load | detect | crop | read | png | total | total with load |
|---|---|---|---|---|---|---|---|
| US | 1.6 (2.1) | 229.4 (310.3) | 0.4 (1.1) | 331.0 (1,105.7; max 1,942.9) | 1.0 (3.8) | 555.8 (1,423.4; max 2,176.0) | 557.1 (1,425.1) |
| UC3M | 207.2 (566.5) | 142.0 (222.9) | 6.4 (28.8) | 1,790.8 (7,478.0; max 41,458.9) | 46.3 (213.5) | 1,987.8 (7,832.3; max 42,837.2) | 2,205.4 (8,162.6) |

  Reader per crop, median (p95): US 331.9 (795.6), UC3M 1,529.8 (6,956.0). Photos at or under 500 ms (total): US 0.333, UC3M 0.008; with load the same (0.333, 0.008).
- Caveats: one pass, no spread, no repeats. The timings may mix sessions (see above). The CPU is an Intel Xeon @ 2.20GHz here and an AMD EPYC 7B12 in notebook 22, and cv2 differs (4.10.0 vs 5.1.0), so the two pipelines' timings are not from one controlled environment. The PNG write is counted in the PaddleOCR total. The conf was chosen on the validation photos that also selected `best.pt`. The UC3M authors' split shares vehicles between train and test (M1b-7). The reader was chosen looking at the same test photos. The US answer key is AI-proposed, human-verified.

