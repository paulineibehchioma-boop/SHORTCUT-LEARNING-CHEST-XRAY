# Shortcut Learning and Masking Sensitivity in Pretrained Chest X-Ray Classifiers

I wrote this project to find out whether publicly available chest X-ray AI models look at the lungs and heart when they make a decision, or whether they lean on things that are not anatomy: image borders, corners, text and marker labels, the X-ray projection (PA or AP), or other parts of the picture that happen to be linked to the label. I tested three frozen pretrained models on six findings, using two public datasets, and I kept every test as reproducible as I could.

This repository holds the code, the Kaggle notebook I used to run it, the aggregate result tables and figures, and a description of what I found. It does **not** contain any chest X-ray images or any VinDr-CXR data (see [Data and licences](#data-and-licences)).

> **Short version of what I found.** When I hid borders, corners, text marks or everything outside the chest, I found no evidence that any of the three models depends on them, as long as I compared each mask with a random mask of the same area. Without that control, 10 of 72 tests looked like shortcuts. The only clear case of dependence on an anatomical region was cardiomegaly, and a one-line heart-to-chest width ratio did as well as the best model. Decision thresholds chosen on one dataset did not carry over to the other.

---

## Contents

1. [What I did and why](#what-i-did-and-why)
2. [Repository layout](#repository-layout)
3. [Data and licences](#data-and-licences)
4. [Models and how I scored each finding](#models-and-how-i-scored-each-finding)
5. [The pipeline, step by step](#the-pipeline-step-by-step)
6. [How to run it](#how-to-run-it)
7. [Results](#results)
8. [Limitations](#limitations)
9. [Reproducibility](#reproducibility)
10. [Citing, licence and contact](#citing-licence-and-contact)

---

## What I did and why

Deep learning models can score well on a chest X-ray benchmark without really learning the disease. This is called *shortcut learning*. Earlier work has shown that models can pick up the hospital, the projection, a text label or even a chest drain instead of the finding itself. A common way to test for this is to hide part of the image and see how much the prediction changes. That test has a weakness that I wanted to deal with: a big black patch disturbs a model whatever it covers, so a drop in performance on its own does not prove a shortcut.

My questions were:

1. How well do three pretrained models perform on NIH ChestX-ray14, and does that hold on an independent dataset (VinDr-CXR) when I keep the decision thresholds fixed?
2. When I hide the lungs, heart or pleura (or keep only them), how much do predictions change compared with hiding a random area of the same size?
3. When I hide non-anatomical content (border, corners, text and marker areas, everything outside the thorax), do predictions change more than they do for an area-matched random mask?
4. Where do the models look according to Grad-CAM, and does that differ between the two datasets?

The six findings I tested were **pneumonia/consolidation, cardiomegaly, pleural effusion, atelectasis, pneumothorax and nodule/mass**.

Along the way I also checked three things that turned out to matter: the **projection** (PA versus AP films), a **non-learned baseline** for cardiomegaly (the cardiothoracic ratio measured from segmentation masks), and **how much my conclusions depend on the fill value** used for masking (black, mean-grey or blur).

![Pipeline overview](docs/figures/fig3_1_pipeline.png)

---

## Repository layout

```
.
├── README.md
├── requirements.txt                 package versions I used (torchxrayvision must be 1.5.7)
├── notebooks/
│   └── shortcut_cxr_main_notebook.ipynb   Kaggle notebook: runs everything in three stages (A, B, C)
├── src/shortcut_cxr/                the library: findings, labels, models, regions, masking, metrics, stats, Grad-CAM, views
├── scripts/                         one script per step (step0 ... step9b), plus label builders and checks
├── configs/                         dataset configs and the fixed NIH thresholds (nih_fixed_thresholds.json)
├── tests/                           unit tests for every step (with small NIH-derived fixtures)
├── results/
│   ├── nih/                         aggregate tables (CSV), figures and the run record for the NIH run
│   └── vindr_cxr/                   aggregate tables (CSV) and figures for the VinDr-CXR run
└── docs/
    ├── figures/                     figures used in this README
    └── EXTERNAL_DATASET_LOCAL_RUN.md   notes on running the external-dataset scripts on a local machine
```

---

## Data and licences

I used two public datasets. **No images or per-image data are included in this repository.**

| Dataset | What I used it for | Labels | Access and terms |
|---|---|---|---|
| **NIH ChestX-ray14** (Wang et al., 2017) | Primary benchmark: 24,215 test images from 2,683 patients (10,770 PA and 13,445 AP). A separate set of 10,003 validation images fixed the decision thresholds. | Text-mined from radiology reports | Public. Cite the dataset when you use it. |
| **VinDr-CXR** (Nguyen et al., 2022), Kaggle *VinBigData Chest X-ray Abnormalities Detection* release | External test: an enriched sample of 2,501 images (2,470 passed my segmentation quality check) | Each image read by 3 radiologists; I counted a finding as present when at least 2 of 3 marked it | Used under the Kaggle competition rules: non-commercial research and academic use only, no redistribution. |

Things I did to respect those terms:

- I ran VinDr-CXR only inside a **private Kaggle notebook**. The notebook's last cells delete the DICOM copies, caches and overlays, and I exported only aggregate tables and charts.
- This repository contains **only aggregate results** for VinDr-CXR (counts, AUROC, sensitivity and similar). It contains no VinDr-CXR images and no image-level files.
- I used the Kaggle competition release, **not** the credentialed PhysioNet release.
- If you want to repeat the VinDr-CXR part, accept the competition rules yourself and run it in your own private notebook. Do not upload the data anywhere.
- The CheXmask segmentation masks I used for NIH images come from a separate public resource (Gaggion et al., 2024). Please check its current terms before reusing it.

Every dataset and software component has its own licence, and I am not a lawyer. Check the current terms on each dataset's own page before you reuse anything.

---

## Models and how I scored each finding

I used three **frozen** DenseNet-121 models from the [TorchXRayVision](https://github.com/mlmed/torchxrayvision) library (version 1.5.7). I did not fine-tune or retrain anything.

| Short name | Trained on |
|---|---|
| `chex` | CheXpert |
| `pc` | PadChest |
| `mimic_ch` | MIMIC-CXR |

- The score for each finding is the **higher of the model's raw outputs** for that finding.
- For **nodule/mass**, the PadChest model uses the higher of its *Nodule* and *Mass* outputs. The CheXpert and MIMIC-CXR models have no Nodule or Mass output, so they use their *Lung Lesion* output. This means the three models do not read exactly the same finding for nodule/mass, and I list it as a limitation.
- **No Finding** is derived: an image is "No Finding" when none of the six findings is flagged.
- I chose each decision threshold **once**, with the Youden index on the 10,003 NIH validation images, and applied it **unchanged** to every later analysis, including VinDr-CXR. They are saved in `configs/nih_fixed_thresholds.json`.
- VinDr-CXR has no separate Pneumonia class, so for that dataset I matched pneumonia/consolidation to **Consolidation only**.

---

## The pipeline, step by step

Each step is a script in `scripts/`, with matching tests in `tests/`. Interrupted long runs continue from where they stopped.

| Step | Script | What it does |
|---|---|---|
| 0 | `step0_hello.py` | Checks the environment, seeds, versions and the data-protection guard |
| 1 | `step1_build_nih_table.py` | Builds and verifies the NIH label table in my six-finding definitions |
| 1b | `step1b_build_vindr_table.py`, `make_vindr_labels_from_kaggle.py` | Builds the VinDr-CXR label table and the enriched sample; converts DICOM to 8-bit images (percentile clipping, polarity fix) |
| 2, 3a | `step2_predict.py`, `step3a_predict_cache.py` | Caches 224 × 224 images and scores them with each frozen model |
| 3b | `step3b_baseline_metrics.py` | AUROC, sensitivity, specificity, calibration and the fixed thresholds, with patient-level bootstrap intervals |
| 4, 5 | `step4a_regions.py`, `step5_conditions.py` | Builds lung, heart and pleura regions on the model grid and checks every masking condition on real images |
| 5b | `step5b_cardiothoracic_ratio.py` | Computes the cardiothoracic ratio from the masks as a non-learned baseline for cardiomegaly |
| 6 | `step6_run_masking.py`, `step6_summarise.py` | Runs every masking condition (and the area-matched random controls and alternative fills), then summarises change in probability and in AUROC |
| 7 | `step7_gradcam.py` | Grad-CAM attribution for every model, finding and eligible image |
| 8 | `step8_statistics.py`, `step8b_view_analysis.py`, `step8c_extra_analyses.py` | Hypothesis tests with Holm correction, PA-versus-AP analysis, target-versus-random contrast, fill robustness and Grad-CAM-versus-masking link |
| 9, 9b | `step9_report.py`, `step9b_run_record.py` | Rebuilds every table and figure from the saved results and writes a run record (versions, weights, seeds, hashes) |

**Masking conditions** (all applied on the 224 × 224 model grid so mask edges stay sharp):

- `target_masked`: the region linked to the finding is hidden
- `target_only`: only that region is kept
- `cross_masked`: a different region is hidden (for example the lungs when testing cardiomegaly)
- `random_area_matched`: a random ellipse with the same area as the target mask, three placements per image
- `border`, `corners`, `marker_text`, `nonanatomical`: border strip, image corners, bright text and marker areas, and everything outside the thorax
- Fills: **black** (primary), **mean-grey** and **blur** (run on a subset of 8,013 NIH images)

**Decision rule for a shortcut:** a non-anatomical mask is flagged only if (1) the change is statistically significant after Holm correction, (2) the median absolute change in probability is at least 0.10 or the AUROC loss is at least 0.05, **and** (3) the change is larger than the change from its area-matched random control.

**Grad-CAM:** computed from the final convolutional layer. For each image I measure the share of attribution inside the target region (`A_inside`), the enrichment inside it (`E_target`, share of attribution divided by share of image area), and the same two values outside the thorax (`A_outside`, `E_outside`).

**Statistics:** 95% patient-level bootstrap intervals (1,000 resamples, all images of a patient resampled together), DeLong, Wilcoxon signed-rank and Mann–Whitney tests, and Holm correction within prespecified families of tests.

The external-dataset scripts (`step10a` to `step10e`) were first written for a small local dataset and are named for it. I reused them unchanged for VinDr-CXR; the notebook renames "Nigerian" to "VinDr-CXR" in the report files. See `docs/EXTERNAL_DATASET_LOCAL_RUN.md`.

---

## How to run it

### Option 1: the Kaggle notebook (what I used)

`notebooks/shortcut_cxr_main_notebook.ipynb` contains the whole project and runs it in three stages, because Kaggle stops a session after about 12 hours and the six-finding run needs roughly 14 to 16 hours of GPU time.

| Stage | Inputs | What it does | About |
|---|---|---|---|
| **A** | NIH ChestX-ray14 + CheXmask | Unit tests, steps 1 to 5, then the main masking passes (step 6) | 8 h |
| **B** | Same + output of stage A | Fill and control passes, then summaries, Grad-CAM, statistics, tables and the run record | 5 to 6 h |
| **C** | Competition data + NIH results from B | The same checks on VinDr-CXR, then comparison with NIH | 2 to 4 h |

Set `STAGE` in the Setup cell, choose a GPU (I used a T4) and run all cells, then attach each stage's output to the next. Keep the notebook **private** when it uses the VinDr-CXR competition data.

### Option 2: run it locally

```bash
git clone <this repository>
cd <this repository>
pip install -r requirements.txt          # torchxrayvision must be 1.5.7

# put the NIH ChestX-ray14 data and the CheXmask masks where configs/datasets/nih_cxr14.yaml expects them
python scripts/step0_hello.py
python scripts/step1_build_nih_table.py
python scripts/step3a_predict_cache.py --weights chex pc mimic_ch --val-images 10000
python scripts/step3b_baseline_metrics.py --boot 1000
python scripts/step5_conditions.py --n 300
python scripts/step6_run_masking.py --limit 300     # quick trial first, then without --limit
python scripts/step6_summarise.py --boot 1000
python scripts/step7_gradcam.py
python scripts/step8_statistics.py
python scripts/step9_report.py
```

Run the tests with `pytest tests/`. The full run needs a GPU and many hours; use the `--limit` trial options first.

---

## Results

All numbers below come from the CSV tables in `results/`. Every interval is a 95% patient-level bootstrap interval.

### 1. Baseline performance on NIH ChestX-ray14

Discrimination was modest. Only the PadChest model was clearly good at cardiomegaly. Nodule/mass was close to chance for two of the three models.

| Finding | chex | pc | mimic_ch |
|---|---|---|---|
| Pneumonia/consolidation | 0.665 | 0.636 | 0.621 |
| Pleural effusion | 0.673 | 0.754 | 0.699 |
| Cardiomegaly (PA images) | 0.659 | **0.868** | 0.607 |
| Atelectasis | 0.564 | 0.653 | 0.602 |
| Pneumothorax | 0.643 | 0.674 | 0.613 |
| Nodule/mass | 0.525 | 0.617 | 0.539 |

(AUROC; intervals are in `results/nih/tables/T2_baseline_performance.csv`.)

![Baseline AUROC](docs/figures/fig4_3_baseline_auroc.png)

### 2. Hiding the target region versus hiding a random area

Hiding the target region cost more AUROC than hiding an equal random area in **9 of 18** model-finding pairs. That includes cardiomegaly in all three models. In 5 pairs the random mask cost significantly more, and 4 were not significant. For the PadChest model, hiding the lungs cost about as much as hiding the heart for cardiomegaly (AUROC loss 0.236 versus 0.215), so its score depends on the heart region but not only on it. Pneumothorax and nodule/mass started near chance, so those small differences should not be over-read. The pattern also changed with the fill: the black-fill result held for AUROC in only 6 of 18 pairs under mean-grey and under blur fills.

![Loss of AUROC under each masking condition](docs/figures/fig4_9_delta_auroc.png)

### 3. Hiding non-anatomical content

This was my most important result.

| | Cells flagged as shortcut reliance |
|---|---|
| Size rule only, no control (NIH) | 10 of 72 |
| With an area-matched random control (NIH) | **0 of 72** |
| With an area-matched random control (VinDr-CXR) | **0 of 72** |

A large black region disturbs these models whatever it covers. Without the control I would have reported 10 apparent shortcuts, and with it, none. This is evidence that I found no reliance on borders, corners, text or outside-thorax content in these conditions. It is not proof that no shortcut exists: devices and chest drains lie inside the thorax and I did not test them.

![Non-anatomical masking versus a random mask of the same area](docs/figures/fig4_13_nonanat.png)

### 4. Cardiomegaly, projection and a simple baseline

- A **cardiothoracic ratio** measured from the segmentation masks reached AUROC **0.806** (0.860 on PA images). The best model (`pc`) reached 0.802 (0.868 on PA), and the ratio beat the other two models clearly.
- AP films gave lower AUROC than PA films in nearly every case.
- The **projection alone**, with no image information, predicted the pneumonia/consolidation label with AUROC **0.614**. Pooled NIH results for that finding were higher than the view-standardised ones by about 0.04 to 0.06.
- The model scores predicted the projection with AUROC above 0.70 in 10 of 18 pairs. This does not show that the models use the projection, but it shows they carry that information, which is why I report results by view.

### 5. Grad-CAM

On NIH, attribution was concentrated inside the thorax for most pairs. It was strongest in the cardiac region for cardiomegaly (median enrichment 4.4 for `pc` and 2.5 for `chex`), and the Grad-CAM enrichment was related to the score drop under masking in 17 of 18 pairs. On VinDr-CXR, attribution outside the thorax was never higher than on NIH.

![Grad-CAM enrichment](docs/figures/fig4_14_gradcam.png)

### 6. External test on VinDr-CXR, with the NIH thresholds unchanged

AUROC on VinDr-CXR was **higher** than on NIH in 14 of 18 pairs (significantly in 11, never significantly lower). I do not read that as the models working better on Vietnamese hospital data: VinDr-CXR labels come from three radiologists and its negatives contain none of the six findings, while NIH labels are text-mined and noisy. What I read from it is that discrimination did not fall on a second dataset.

The **operating points did not transfer**. Sensitivity at the NIH thresholds was often much lower on VinDr-CXR:

| Finding, model | NIH sensitivity | VinDr-CXR sensitivity |
|---|---|---|
| Pneumothorax, `pc` | 0.719 | 0.190 |
| Pneumothorax, `chex` | 0.796 | 0.483 |
| Pleural effusion, `pc` | 0.909 | 0.629 |
| Cardiomegaly, `pc` | 0.900 | 0.670 |

One model (`mimic_ch`) flagged 73% to 83% of VinDr-CXR images for pneumonia/consolidation, cardiomegaly and pneumothorax.

![AUROC on VinDr-CXR versus NIH](docs/figures/fig4_15_auroc_vindr.png)
![Sensitivity at the fixed thresholds](docs/figures/fig4_16_sens_vindr.png)

### What I conclude

- I found **no evidence** that the three models rely on non-anatomical content under an area-matched control, on either dataset.
- Only **cardiomegaly** showed clear dependence on its anatomical region, and a simple ratio matched the best model.
- Baselines were weak for several findings, so "no evidence of a shortcut" must not be read as "no shortcut".
- **Thresholds must be validated locally** before any use in a new setting.

All tables are in `results/nih/tables/` and `results/vindr_cxr/tables/`, with matching figures next to them.

---

## Limitations

- Only three frozen models were tested, and nodule/mass is read from slightly different outputs in the three models.
- Baseline discrimination was close to chance for several finding-model pairs, which limits what masking can show.
- NIH labels are text-mined and noisy, and the two datasets define pneumonia/consolidation differently.
- My VinDr-CXR sample is enriched, so prevalence and calibration were not interpreted. Atelectasis (62 positives) and pneumothorax (58) have few positives, and the projection of VinDr-CXR images is unknown.
- The NIH and VinDr-CXR masks come from two different segmentation models, and I did not check how well they agree.
- VinDr-CXR images were resized to a square without keeping the aspect ratio. I did not test the effect.
- Masks are coarse, results depend on the fill value, and shortcuts inside the thorax (devices, drains) were not tested.
- I added several analyses (the random control, projection, fill robustness, the cardiothoracic ratio) after seeing the first results.
- I used no data from African hospitals, so these results say nothing directly about performance on West African images.

---

## Reproducibility

- Random seed 42, deterministic mode on.
- My NIH run used Python 3.13, PyTorch 2.11, torchxrayvision 1.5.7 and a Tesla T4 GPU; the full package list, model-weight hashes and file hashes are in `results/nih/run_record.md`.
- The thresholds I used are in `configs/nih_fixed_thresholds.json`.
- Every step has unit tests in `tests/`, and the notebook runs them before the long jobs.
- Finished pieces of the long masking run are saved, so interrupted runs continue instead of restarting.

---

## Citing, licence and contact

If you use this work, please cite it as:

> [[P.C Ibeh et al. (2026). *Shortcut Learning and Masking Sensitivity in Pretrained Chest X-Ray Classifiers Across Public Datasets*. [GitHub repository / Zenodo DOI].

The code is released under the licence in `LICENSE` (MIT). That licence covers my code only. The datasets, model weights and segmentation masks keep their own licences.

**Contact:** [[Ibeh Pauline Chioma, ibehchioma43@gmail.com]

### References

- Wang, X. et al. (2017). ChestX-ray8: hospital-scale chest X-ray database and benchmarks. *CVPR*.
- Nguyen, H. Q. et al. (2022). VinDr-CXR: an open dataset of chest X-rays with radiologist's annotations. *Scientific Data*, 9, 429.
- Cohen, J. P. et al. (2022). TorchXRayVision: a library of chest X-ray datasets and models. *PMLR*, 172.
- Gaggion, N. et al. (2024). CheXmask: a large-scale dataset of anatomical segmentation masks for multi-center chest X-ray images. *Scientific Data*, 11, 511.
- Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2, 665–673.
- Selvaraju, R. R. et al. (2017). Grad-CAM: visual explanations from deep networks via gradient-based localization. *ICCV*.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
