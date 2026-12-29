# Step 10: Nigerian images (unlabeled), same frozen pipeline

Run on the LOCAL / hospital machine only. All three scripts refuse to run on Kaggle (configs/datasets/nigerian_local.yaml).
Only the model and segmentation weights are downloaded; no image leaves the machine.

## One-time setup
    pip install -r requirements.txt
    # put the images (DICOM, PNG or JPEG, any sub-folders) in  data/nigerian_cxr/   (or pass --data-dir)
    # copy your NIH `results` folder next to the project (needed only for the NIH comparison)

## Run (about 10-30 min on CPU for ~100 images, seconds on GPU)
    python scripts/step10a_nigeria_prepare.py --data-dir data/nigerian_cxr
    #  -> open outputs/nigeria/private/qc_overlays_*.png and check EVERY image's regions
    #  -> optional: fill `manual_decision` (keep / drop) in outputs/nigeria/tables/nigeria_qc_review.csv, then rerun with
    #     --qc-review outputs/nigeria/tables/nigeria_qc_review.csv
    #  -> optional: your own masks as <file stem>_lung.png / <file stem>_heart.png in a folder, pass --mask-dir
    python scripts/step10b_nigeria_run.py
    python scripts/step10c_nigeria_analysis.py --nih-results ../results [--nih-masking-dir ../masking]
    python scripts/step10d_nigeria_labeled.py --labels nigerian_labels.csv --nih-results ../results   # only when labels exist

Everything for Chapter Four is in outputs/nigeria/report/ (tables N1-N11 as CSV and one xlsx, figures FN1-FN4,
nigeria_summary.md). `python tests/test_step10.py` runs the synthetic self-test (no patient data, no torch needed).

## Images sorted into one folder per finding (no CSV yet)
    data/nigerian_cxr/pneumonia/...   data/nigerian_cxr/cardiomegaly/...   data/nigerian_cxr/effusion/...
    python scripts/make_nigeria_labels_from_folders.py --data-dir data/nigerian_cxr --out nigerian_labels.csv
Run 10a with --data-dir data/nigerian_cxr (all sub-folders together), then 10b, 10c and 10d. With ~1500 images expect
roughly 2-4 hours on CPU for 10b (minutes on a GPU; add `--alt-fills` with no value to skip the extra fills and save a third).
In 10a, look at every flagged (CHECK) overlay plus a random sample of the rest rather than all 75 sheets.
This is a one-vs-rest design: the other folders' images are ASSUMED negative, so AUROC/specificity are approximate and
prevalence, ECE and Brier are left empty. Table L6 shows whether the folders also differ in view, size, device or geometry.

## Now that the images are labeled: step 10d
    python scripts/step10d_nigeria_labeled.py --labels nigerian_labels.csv --nih-results ../results
labels.csv: one row per image, `file` (original name or stem) or `image_id`, plus `pneumonia_consolidation` (or `pneumonia` and
`consolidation`), `cardiomegaly`, `pleural_effusion` as 1/0. Empty, -1 or "uncertain" = unknown (that image is left out for that
finding). It adds AUROC with CIs, sensitivity/specificity at the fixed NIH thresholds, ECE/Brier, delta-AUROC under masking, the
full decision rule (probability AND AUROC arm) and Grad-CAM by true label, each with the NIH value beside it. Results with fewer
than --min-per-class (default 10) positives or negatives are marked not reportable. The Nigeria-vs-NIH AUROC test is an
approximation from the two confidence intervals (NIH per-image scores are not in the results folder).

## What it does and does not give you (without labels)
Label-free: share flagged at the fixed NIH thresholds (vs the NIH test set), model agreement, dP and flip rate under every
masking condition, Holm-adjusted paired tests (families B, D, S, N), the probability arm of the decision rule, derived
No Finding under masking, fill robustness, Grad-CAM enrichment (NIH vs Nigeria, Mann-Whitney) and its link to dP.
NOT possible without labels (table N11): AUROC, delta-AUROC, sensitivity/specificity, calibration, the AUROC arm of the rule.
"Model-flagged" is a prediction, not a diagnosis: never call it prevalence.

## Things to state in Chapter Three/Four
* Segmentation differs from NIH: NIH used CheXmask; here TorchXRayVision PSPNet (ChestX-Det) + clean-up, screened by
  automatic rules and your visual check. Region sizes may differ systematically.
* The weight check (outputs/nigeria/results/nigeria_weights_check.csv) must say MATCH for all three models.
* With ~100 images the intervals are wide; non-significance is not evidence of no effect.
* Patient IDs are used for clustering when the DICOM has them; otherwise every image is its own patient.
* private/ (key.csv, salt.txt, overlays) holds identifiers or patient images: never share or put in the thesis.
