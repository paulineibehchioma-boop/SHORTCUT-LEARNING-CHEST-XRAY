# VinDr-CXR images: label-free results (generated)

Images read: 2501; regions usable for masking and Grad-CAM: 2470. Thresholds are the NIH validation thresholds; nothing was refitted.

## Share flagged at the fixed NIH thresholds
| model | target | n_images | flag_rate | flag_lo | flag_hi | nih_flag_rate | diff_vs_nih | p_vs_nih_holm |
|---|---|---|---|---|---|---|---|---|
| chex | pneumonia_consolidation | 2501 | 0.341 | 0.323 | 0.36 | 0.677 | -0.336 | 1.02e-256 |
| chex | cardiomegaly | 2501 | 0.517 | 0.497 | 0.537 | 0.78 | -0.263 | 6.38e-183 |
| chex | pleural_effusion | 2501 | 0.415 | 0.396 | 0.435 | 0.733 | -0.318 | 8.46e-243 |
| chex | atelectasis | 2501 | 0.399 | 0.38 | 0.419 | 0.749 | -0.35 | 2.32e-298 |
| chex | pneumothorax | 2501 | 0.233 | 0.217 | 0.25 | 0.651 | -0.418 | 0 |
| chex | nodule_mass | 2501 | 0.468 | 0.449 | 0.488 | 0.782 | -0.313 | 7.81e-255 |
| chex | no_finding (none flagged) | 2501 | 0.386 | 0.367 | 0.405 | 0.13 | 0.256 | 2.23e-225 |
| pc | pneumonia_consolidation | 2501 | 0.563 | 0.544 | 0.583 | 0.721 | -0.158 | 7.69e-63 |
| pc | cardiomegaly | 2501 | 0.257 | 0.24 | 0.275 | 0.523 | -0.266 | 9.77e-160 |
| pc | pleural_effusion | 2501 | 0.222 | 0.206 | 0.239 | 0.65 | -0.428 | 0 |
| pc | atelectasis | 2501 | 0.628 | 0.609 | 0.647 | 0.688 | -0.0601 | 4.74e-10 |
| pc | pneumothorax | 2501 | 0.144 | 0.13 | 0.158 | 0.49 | -0.346 | 1.05e-291 |
| pc | nodule_mass | 2501 | 0.349 | 0.33 | 0.368 | 0.589 | -0.24 | 6.11e-128 |
| pc | no_finding (none flagged) | 2501 | 0.166 | 0.152 | 0.181 | 0.088 | 0.078 | 1.31e-34 |
| mimic_ch | pneumonia_consolidation | 2501 | 0.732 | 0.714 | 0.749 | 0.647 | 0.0851 | 4.17e-19 |
| mimic_ch | cardiomegaly | 2501 | 0.807 | 0.791 | 0.822 | 0.885 | -0.0781 | 5.49e-29 |
| mimic_ch | pleural_effusion | 2501 | 0.444 | 0.424 | 0.463 | 0.62 | -0.176 | 1.1e-69 |
| mimic_ch | atelectasis | 2501 | 0.544 | 0.524 | 0.563 | 0.758 | -0.214 | 1.66e-119 |
| mimic_ch | pneumothorax | 2501 | 0.834 | 0.819 | 0.848 | 0.634 | 0.2 | 1.83e-106 |
| mimic_ch | nodule_mass | 2501 | 0.496 | 0.477 | 0.516 | 0.526 | -0.0299 | 0.00569 |
| mimic_ch | no_finding (none flagged) | 2501 | 0.088 | 0.0775 | 0.0997 | 0.0971 | -0.00912 | 0.129 |

## Decision rule, probability arm only (the AUROC arm needs labels)
0 of 72 model x finding x condition cells have a significant, median |dP| >= 0.1 effect; 0 of them also exceed the area-matched control.
Same probability-arm outcome as NIH in 64 of 72 cells.

## What could not be tested without labels
| analysis | why_it_cannot_be_done |
|---|---|
| AUROC and its bootstrap interval, NIH versus VinDr-CXR comparison of discrimination | needs a reference label for each image |
| Sensitivity and specificity at the fixed thresholds | needs a reference label |
| Calibration (expected calibration error, Brier score) | needs a reference label |
| Delta-AUROC under masking and the AUROC arm of the decision rule (Section 3.11) | needs a reference label |
| Grad-CAM attention in truly positive versus truly negative images | needs a reference label; model-flagged images are used instead and are not the same thing |
| PA versus AP analysis | only possible for images whose DICOM ViewPosition tag is filled in |
