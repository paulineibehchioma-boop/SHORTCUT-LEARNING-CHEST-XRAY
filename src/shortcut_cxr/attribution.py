"""Grad-CAM feature attribution (Chapter Three, Section 3.9).

Grad-CAM is computed on the last feature map of the frozen DenseNet-121 (7 x 7 x 1024, after the final
ReLU, i.e. exactly what is global-average-pooled and fed to the classifier):

    alpha_k = mean over the 7 x 7 positions of  d logit / d A_k
    CAM     = ReLU( sum_k alpha_k A_k )         -> upsampled bilinearly to 224 x 224 -> divided by its maximum

The gradient is taken on the raw output (logit) of the finding's output unit. For pneumonia/consolidation
the unit with the larger probability (Pneumonia or Consolidation) is used for each image, which matches
the maximum rule used for the finding's score.

Maximum-normalisation does not change any of the fractions below (they are ratios of sums of the same map).

    A_inside   = 100 * sum_{i in R_t} H_i / sum_{i in I} H_i        (target region R_t)
    A_outside  = 100 * sum_{i in N}   H_i / sum_{i in I} H_i        (N = everything outside the thoracic region)
    E_target   = (A_inside  / 100) / (Area(R_t) / Area(I))
    E_outside  = (A_outside / 100) / (Area(N)   / Area(I))
"""
from __future__ import annotations

import numpy as np

GRID = 224


# ---------------------------------------------------------------- the measures (numpy only)
def attribution_metrics(cam, target, nonanat) -> dict:
    """cam (B, H, W) >= 0; target and nonanat boolean (B, H, W). Returns one value per image.

    Images whose map is all zero (nothing to distribute) get NaN and cam_zero = True.
    Images whose region is empty get NaN for that region's enrichment.
    """
    cam = np.clip(np.asarray(cam, dtype=np.float64), 0.0, None)
    target, nonanat = np.asarray(target, dtype=bool), np.asarray(nonanat, dtype=bool)
    total = cam.sum(axis=(1, 2))
    inside = (cam * target).sum(axis=(1, 2))
    outside = (cam * nonanat).sum(axis=(1, 2))
    area_t, area_n = target.mean(axis=(1, 2)), nonanat.mean(axis=(1, 2))
    zero = total <= 0
    with np.errstate(divide="ignore", invalid="ignore"):
        a_in, a_out = 100.0 * inside / total, 100.0 * outside / total
        e_t, e_n = (a_in / 100.0) / area_t, (a_out / 100.0) / area_n
    for arr in (a_in, a_out, e_t, e_n):
        arr[zero] = np.nan
    e_t[area_t == 0] = np.nan
    e_n[area_n == 0] = np.nan
    return dict(A_inside=a_in, A_outside=a_out, E_target=e_t, E_outside=e_n,
                target_area=area_t, nonanat_area=area_n, cam_zero=zero)


def bilinear_reference(cam_small: np.ndarray, size: int = GRID) -> np.ndarray:
    """Pure-numpy twin of torch's bilinear upsampling with align_corners=False (used to test the torch code)."""
    h, w = cam_small.shape
    def axis(n_in):
        src = (np.arange(size) + 0.5) * n_in / size - 0.5
        src = np.clip(src, 0, None)
        i0 = np.minimum(np.floor(src).astype(int), n_in - 1)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, src - i0
    y0, y1, fy = axis(h)
    x0, x1, fx = axis(w)
    top = cam_small[y0][:, x0] * (1 - fx) + cam_small[y0][:, x1] * fx
    bot = cam_small[y1][:, x0] * (1 - fx) + cam_small[y1][:, x1] * fx
    return top * (1 - fy)[:, None] + bot * fy[:, None]


# ---------------------------------------------------------------- the torch part
def forward_parts(model, x):
    """Return (A, logits): A = ReLU(last feature map) as a leaf tensor, logits = classifier(pool(A)).

    The backbone runs without gradients (Grad-CAM only needs d logit / d A), so this is cheap.
    The model must have its library operating-point rescaling switched off (model.op_threshs = None).
    """
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        a = F.relu(model.features(x))
    a = a.detach().requires_grad_(True)
    logits = model.classifier(F.adaptive_avg_pool2d(a, 1).flatten(1))
    return a, logits


def cam_from_parts(a, logits, unit, size: int = GRID):
    """Grad-CAM for output unit `unit` (LongTensor, one index per image). Returns (B, size, size) in [0, 1]."""
    import torch
    import torch.nn.functional as F
    chosen = logits.gather(1, unit[:, None]).sum()
    (grad,) = torch.autograd.grad(chosen, a, retain_graph=True)
    alpha = grad.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((alpha * a).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=(size, size), mode="bilinear", align_corners=False)[:, 0].clamp_min(0)
    peak = cam.amax(dim=(1, 2), keepdim=True)
    return (cam / peak.clamp_min(1e-12)).detach()


def check_forward_matches(model, x, tol: float = 1e-3) -> float:
    """Our split forward pass must reproduce model(x); returns the largest absolute difference."""
    import torch
    with torch.no_grad():
        ref = model(x)
    _, logits = forward_parts(model, x)
    diff = float((logits.detach() - ref).abs().max())
    if diff > tol:
        raise RuntimeError(f"Grad-CAM forward pass differs from the model by {diff:.3g}; "
                           "check that model.op_threshs is None and the model is a DenseNet")
    return diff


# ---------------------------------------------------------------- summary table (numpy / pandas only)
MEASURES = ["A_inside", "E_target", "A_outside", "E_outside"]


def summarise_attribution(per_image, boot: int = 1000, seed: int = 42):
    """One row per model x finding x sample (positives / negatives / all): distribution of every measure.

    Means carry a patient-level bootstrap 95% interval. share_*_gt1 is the share of images with
    enrichment above 1 (attribution denser than the region's share of the image).
    """
    import pandas as pd
    from .masking_metrics import mean_boots
    from .metrics import patient_weights

    rows = []
    for (model, finding), g in per_image.groupby(["model", "finding"], sort=False):
        for sample, sel in (("positives", g["label"] == 1), ("negatives", g["label"] == 0),
                            ("all", np.ones(len(g), dtype=bool))):
            part = g[sel]
            valid = ~part["cam_zero"].to_numpy(dtype=bool)
            part = part[valid]
            if len(part) < 2:
                continue
            row = dict(model=model, finding=finding, sample=sample, n_images=int(len(part)),
                       n_patients=int(part["patient_id"].nunique()),
                       n_cam_zero=int((~valid).sum()),
                       target_area_mean=float(part["target_area"].mean()),
                       nonanat_area_mean=float(part["nonanat_area"].mean()))
            W = patient_weights(part["patient_id"].to_numpy(), boot, seed)
            for m in MEASURES:
                v = part[m].to_numpy(dtype=float)
                ok = ~np.isnan(v)
                if ok.sum() < 2:
                    continue
                q25, med, q75 = np.percentile(v[ok], [25, 50, 75])
                b = mean_boots(v[ok], W[:, ok])
                lo, hi = np.nanpercentile(b, [2.5, 97.5])
                row.update({f"{m}_mean": float(v[ok].mean()), f"{m}_mean_lo": float(lo), f"{m}_mean_hi": float(hi),
                            f"{m}_median": float(med), f"{m}_q25": float(q25), f"{m}_q75": float(q75)})
                if m.startswith("E_"):
                    row[f"share_{m}_gt1"] = float((v[ok] > 1).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def select_unit(logits, pathologies, finding):
    """Output unit Grad-CAM explains for a finding: its single output, or, when the score is the higher of two
    outputs (pneumonia/consolidation, nodule/mass), the output with the higher logit for each image.
    Returns (unit index tensor, array of output names)."""
    import numpy as np
    import torch
    from .findings import available_raw
    names = available_raw(finding, pathologies)
    cands = [list(pathologies).index(n) for n in names]
    if len(cands) == 1:
        return (torch.full((logits.shape[0],), cands[0], dtype=torch.long, device=logits.device),
                np.full(logits.shape[0], names[0]))
    k = logits[:, cands].argmax(dim=1)
    unit = torch.tensor(cands, device=logits.device)[k]
    return unit, np.array(names)[k.cpu().numpy()]
