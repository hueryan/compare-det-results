"""IoU calculation, greedy detection matching, scale/class filtering, and diff masks."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# COCO standard pixel area thresholds
SMALL_MAX_AREA = 32.0 * 32.0    # 1024 px^2
MEDIUM_MAX_AREA = 96.0 * 96.0   # 9216 px^2
SCALE_ORDER = ("small", "medium", "large")


def box_areas(boxes: np.ndarray) -> np.ndarray:
    """Compute pixel areas for (N, 4) boxes in [x1, y1, x2, y2] format."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=float)
    return np.clip(boxes[:, 2] - boxes[:, 0], 0.0, None) * np.clip(boxes[:, 3] - boxes[:, 1], 0.0, None)


def box_scale_label(area: float) -> str:
    """Classify a box area into COCO scale bucket: small / medium / large."""
    if area < SMALL_MAX_AREA:
        return "small"
    if area < MEDIUM_MAX_AREA:
        return "medium"
    return "large"


def _scale_mask(areas: np.ndarray, scale: str) -> np.ndarray:
    if scale == "all":
        return np.ones(len(areas), dtype=bool)
    if scale == "small":
        return areas < SMALL_MAX_AREA
    if scale == "medium":
        return (areas >= SMALL_MAX_AREA) & (areas < MEDIUM_MAX_AREA)
    if scale == "large":
        return areas >= MEDIUM_MAX_AREA
    raise ValueError(f"Unsupported scale '{scale}'. Expected one of: all, small, medium, large")


def filter_by_classes(boxes: np.ndarray, classes: set[int] | None) -> np.ndarray:
    """Keep only boxes whose class ID is in `classes`."""
    if classes is None or len(boxes) == 0:
        return boxes
    keep = np.isin(boxes[:, 0].astype(int), list(classes))
    return boxes[keep]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between boxes `a` (N, 4) and `b` (M, 4) in xyxy format."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=float)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0.0, None) * np.clip(y2 - y1, 0.0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def prf1(tp: int, fp: int, fn: int, n_gt: int | None = None) -> tuple[float, float, float]:
    """Compute (precision, recall, f1) safely."""
    total_gt = (tp + fn) if n_gt is None else n_gt
    p = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if total_gt == 0 else 0.0)
    r = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return p, r, f1


@dataclass
class Match:
    gt_hit: np.ndarray          # bool (N_gt,)
    pred_tp: np.ndarray         # bool (N_pred,)
    pred_gt_idx: np.ndarray     # int  (N_pred,), matched GT index or -1
    tp: int = 0
    fp: int = 0
    fn: int = 0
    p: float = 0.0
    r: float = 0.0
    f1: float = 0.0
    extra: dict = field(default_factory=dict)


def match(gt: np.ndarray, pred: np.ndarray, iou_thr: float, class_agnostic: bool) -> Match:
    """Greedy, confidence-ordered, one-to-one matching (VOC/COCO style)."""
    gt_hit = np.zeros(len(gt), dtype=bool)
    pred_tp = np.zeros(len(pred), dtype=bool)
    pred_gt_idx = np.full(len(pred), -1, dtype=int)

    if len(gt) and len(pred):
        ious = iou_matrix(pred[:, 1:5], gt[:, 1:5])
        if not class_agnostic:
            ious = ious * (pred[:, None, 0] == gt[None, :, 0])
        for i in np.argsort(-pred[:, 5]):
            cand = np.where(~gt_hit & (ious[i] >= iou_thr))[0]
            if len(cand):
                j = int(cand[np.argmax(ious[i, cand])])
                gt_hit[j] = True
                pred_tp[i] = True
                pred_gt_idx[i] = j

    tp = int(pred_tp.sum())
    fp = int(len(pred) - tp)
    fn = int(len(gt) - gt_hit.sum())
    p, r, f1 = prf1(tp, fp, fn, n_gt=len(gt))
    return Match(gt_hit=gt_hit, pred_tp=pred_tp, pred_gt_idx=pred_gt_idx, tp=tp, fp=fp, fn=fn, p=p, r=r, f1=f1)


@dataclass
class SubsetStats:
    """Scale-aware (or full) metrics and visibility masks for one model on one image."""
    n_gt: int
    tp: int
    fp: int
    fn: int
    p: float
    r: float
    f1: float
    gt_mask: np.ndarray
    pred_mask: np.ndarray


def compute_subset_metrics(gt: np.ndarray, pred: np.ndarray, m: Match, scale: str = "all") -> SubsetStats:
    """Compute COCO-style scale-bucket metrics from a full-image Match.

    Matched TPs inherit the matched GT's scale bucket; unmatched FPs use the
    prediction's own area.
    """
    gt_areas = box_areas(gt[:, 1:5]) if len(gt) else np.zeros((0,), dtype=float)
    pred_areas = box_areas(pred[:, 1:5]) if len(pred) else np.zeros((0,), dtype=float)

    gt_mask = _scale_mask(gt_areas, scale)
    pred_own_mask = _scale_mask(pred_areas, scale)

    pred_mask = np.zeros(len(pred), dtype=bool)
    for i in range(len(pred)):
        if m.pred_tp[i]:
            pred_mask[i] = bool(gt_mask[m.pred_gt_idx[i]])
        else:
            pred_mask[i] = bool(pred_own_mask[i])

    tp = int((m.gt_hit & gt_mask).sum())
    fn = int((~m.gt_hit & gt_mask).sum())
    fp = int((~m.pred_tp & pred_mask).sum())
    n_gt = int(gt_mask.sum())
    p, r, f1 = prf1(tp, fp, fn, n_gt=n_gt)
    return SubsetStats(n_gt=n_gt, tp=tp, fp=fp, fn=fn, p=p, r=r, f1=f1, gt_mask=gt_mask, pred_mask=pred_mask)


@dataclass
class DiffMasks:
    """Detailed comparison masks between the better model and worse model on one image."""
    fixed_gt: np.ndarray       # better hit, worse missed (GT mask)
    new_miss_gt: np.ndarray    # better missed, worse hit (GT mask)
    common_tp_gt: np.ndarray   # both hit (GT mask)
    common_fn_gt: np.ndarray   # both missed (GT mask)
    b_fixed_tp: np.ndarray     # better TPs covering fixed_gt
    b_common_tp: np.ndarray    # better TPs covering common_tp_gt
    w_new_miss_tp: np.ndarray  # worse TPs covering new_miss_gt
    w_common_tp: np.ndarray    # worse TPs covering common_tp_gt
    removed_fp: np.ndarray     # worse FPs eliminated by better model
    new_fp: np.ndarray         # better FPs not present in worse model


def _unmatched_fp_diff(
    src_pred: np.ndarray,
    src_m: Match,
    other_pred: np.ndarray,
    other_m: Match,
    iou_thr: float,
    class_agnostic: bool,
    src_active: np.ndarray | None = None,
) -> np.ndarray:
    """Return bool mask of `src_pred` FPs that are NOT repeated as FPs in `other_pred`."""
    n_src = len(src_pred)
    out = np.zeros(n_src, dtype=bool)
    if n_src == 0:
        return out
    other_fp_mask = ~other_m.pred_tp
    ious = iou_matrix(src_pred[:, 1:5], other_pred[:, 1:5]) if len(other_pred) else np.zeros((n_src, 0))
    for i in range(n_src):
        if src_m.pred_tp[i]:
            continue
        if src_active is not None and not src_active[i]:
            continue
        if len(other_pred) == 0:
            out[i] = True
            continue
        same_cls = True if class_agnostic else (other_pred[:, 0] == src_pred[i, 0])
        repeated = np.any((ious[i] >= iou_thr) & other_fp_mask & same_cls)
        if not repeated:
            out[i] = True
    return out


def compute_diff_masks(
    gt: np.ndarray,
    b: np.ndarray,
    mb: Match,
    w: np.ndarray,
    mw: Match,
    iou_thr: float,
    class_agnostic: bool,
    gt_active: np.ndarray | None = None,
    b_active: np.ndarray | None = None,
    w_active: np.ndarray | None = None,
) -> DiffMasks:
    """Compute exact GT and prediction difference masks between better and worse models."""
    g_act = np.ones(len(gt), dtype=bool) if gt_active is None else gt_active

    fixed_gt = mb.gt_hit & ~mw.gt_hit & g_act
    new_miss_gt = ~mb.gt_hit & mw.gt_hit & g_act
    common_tp_gt = mb.gt_hit & mw.gt_hit & g_act
    common_fn_gt = ~mb.gt_hit & ~mw.gt_hit & g_act

    b_fixed_tp = np.array(
        [(mb.pred_gt_idx[i] >= 0) and bool(fixed_gt[mb.pred_gt_idx[i]]) for i in range(len(b))],
        dtype=bool,
    )
    b_common_tp = np.array(
        [(mb.pred_gt_idx[i] >= 0) and bool(common_tp_gt[mb.pred_gt_idx[i]]) for i in range(len(b))],
        dtype=bool,
    )
    w_new_miss_tp = np.array(
        [(mw.pred_gt_idx[i] >= 0) and bool(new_miss_gt[mw.pred_gt_idx[i]]) for i in range(len(w))],
        dtype=bool,
    )
    w_common_tp = np.array(
        [(mw.pred_gt_idx[i] >= 0) and bool(common_tp_gt[mw.pred_gt_idx[i]]) for i in range(len(w))],
        dtype=bool,
    )

    removed_fp = _unmatched_fp_diff(w, mw, b, mb, iou_thr, class_agnostic, src_active=w_active)
    new_fp = _unmatched_fp_diff(b, mb, w, mw, iou_thr, class_agnostic, src_active=b_active)

    return DiffMasks(
        fixed_gt=fixed_gt,
        new_miss_gt=new_miss_gt,
        common_tp_gt=common_tp_gt,
        common_fn_gt=common_fn_gt,
        b_fixed_tp=b_fixed_tp,
        b_common_tp=b_common_tp,
        w_new_miss_tp=w_new_miss_tp,
        w_common_tp=w_common_tp,
        removed_fp=removed_fp,
        new_fp=new_fp,
    )


def accumulate_breakdown(
    gt: np.ndarray,
    pred: np.ndarray,
    m: Match,
    by_class: dict[int, list[int]],
    by_scale: dict[str, list[int]],
    gt_active: np.ndarray | None = None,
    pred_active: np.ndarray | None = None,
) -> None:
    """Accumulate [tp, fp, fn] counts into `by_class` and `by_scale` dictionaries."""
    gt_areas = box_areas(gt[:, 1:5]) if len(gt) else np.zeros((0,), dtype=float)
    pred_areas = box_areas(pred[:, 1:5]) if len(pred) else np.zeros((0,), dtype=float)

    for j in range(len(gt)):
        if gt_active is not None and not gt_active[j]:
            continue
        cls_id = int(gt[j, 0])
        sc = box_scale_label(float(gt_areas[j]))
        c_bucket = by_class.setdefault(cls_id, [0, 0, 0])
        s_bucket = by_scale.setdefault(sc, [0, 0, 0])
        if m.gt_hit[j]:
            c_bucket[0] += 1
            s_bucket[0] += 1
        else:
            c_bucket[2] += 1
            s_bucket[2] += 1

    for i in range(len(pred)):
        if m.pred_tp[i]:
            continue
        if pred_active is not None and not pred_active[i]:
            continue
        cls_id = int(pred[i, 0])
        sc = box_scale_label(float(pred_areas[i]))
        c_bucket = by_class.setdefault(cls_id, [0, 0, 0])
        s_bucket = by_scale.setdefault(sc, [0, 0, 0])
        c_bucket[1] += 1
        s_bucket[1] += 1
