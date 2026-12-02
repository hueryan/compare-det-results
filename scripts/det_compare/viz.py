"""Visualization utilities: box rendering, diff panels, legends, and zoom-in insets."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io_utils import write_yolo_txt
from .matching import DiffMasks, Match, SubsetStats

YELLOW = (255, 215, 0)
GREEN = (40, 200, 60)
RED = (230, 40, 40)
BLUE = (40, 120, 255)
CYAN = (0, 220, 255)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)

_FONT_CANDIDATES = (
    "DejaVuSans-Bold.ttf",
    "Arial Bold.ttf",
    "arialbd.ttf",
    "DejaVuSans.ttf",
    "Arial.ttf",
    "arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def load_font(size: int):
    """Load a TrueType font across Windows/Linux/macOS with safe Pillow fallback."""
    size = max(10, int(size))
    for name in _FONT_CANDIDATES:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def font_height(font) -> int:
    """Measure pixel height of a font safely without relying on `font.size`."""
    probe = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    tb = probe.textbbox((0, 0), "Ag", font=font)
    return max(10, int(tb[3] - tb[1]))


def dashed_line(d: ImageDraw.ImageDraw, p0: tuple[float, float], p1: tuple[float, float], color, width: int, dash: int = 8) -> None:
    ax, ay = p0
    bx, by = p1
    length = float(np.hypot(bx - ax, by - ay))
    if length < 1e-3:
        return
    n = max(1, int(length // (dash * 2)))
    for k in range(n + 1):
        t0 = (2 * k * dash) / length
        t1 = min(1.0, ((2 * k + 1) * dash) / length)
        if t0 >= 1.0:
            break
        d.line(
            [(ax + (bx - ax) * t0, ay + (by - ay) * t0), (ax + (bx - ax) * t1, ay + (by - ay) * t1)],
            fill=color,
            width=width,
        )


def dashed_rect(d: ImageDraw.ImageDraw, box: tuple[float, float, float, float], color, width: int, dash: int = 8) -> None:
    x1, y1, x2, y2 = box
    for p0, p1 in (
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ):
        dashed_line(d, p0, p1, color, width, dash=dash)


def draw_boxes(
    img: Image.Image,
    items: Sequence[tuple[np.ndarray, tuple[int, int, int], bool, bool]],
    names: list[str] | None,
    lw: int,
    font,
    show_label: bool = True,
    show_conf: bool = True,
) -> Image.Image:
    """Draw boxes onto `img`. Each item is (box_row, color, dashed, item_show_conf)."""
    d = ImageDraw.Draw(img)
    W, H = img.size
    for row, color, dashed, item_show_conf in items:
        c, x1, y1, x2, y2, conf = row
        box = (float(x1), float(y1), float(x2), float(y2))
        if dashed:
            dashed_rect(d, box, color, lw)
        else:
            d.rectangle(box, outline=color, width=lw)

        if not show_label:
            continue

        label = names[int(c)] if names and 0 <= int(c) < len(names) else str(int(c))
        if show_conf and item_show_conf:
            label += f" {conf:.2f}"
        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0] + 4, tb[3] - tb[1] + 4
        tx = max(0.0, min(float(x1), max(0.0, W - tw)))
        ty = y1 - th if y1 - th >= 0 else min(float(y1), max(0.0, H - th))
        d.rectangle((tx, ty, tx + tw, ty + th), fill=color)
        text_col = BLACK if color == YELLOW else WHITE
        d.text((tx + 2, ty + 1), label, fill=text_col, font=font)
    return img


def add_bars(img: Image.Image, title: str, legend: bool, font, show_bars: bool = True) -> Image.Image:
    """Add optional top title bar and bottom legend bar to an image."""
    if not show_bars or (not title and not legend):
        return img
    W, H = img.size
    fh = font_height(font)
    th = fh + 14 if title else 0
    lh = fh + 12 if legend else 0
    canvas = Image.new("RGB", (W, H + th + lh), WHITE)
    canvas.paste(img, (0, th))
    d = ImageDraw.Draw(canvas)
    if title:
        tb = d.textbbox((0, 0), title, font=font)
        d.text(((W - (tb[2] - tb[0])) / 2.0, 6), title, fill=BLACK, font=font)
    if legend:
        x, y = 8.0, float(H + th + 5)
        for txt, col in (
            ("GT", YELLOW),
            ("  |  ", BLACK),
            ("TP", GREEN),
            ("  |  ", BLACK),
            ("Missed GT (FN, dashed)", RED),
            ("  |  ", BLACK),
            ("False positive (FP)", BLUE),
        ):
            d.text((x, y), txt, fill=col, font=font)
            x += d.textlength(txt, font=font)
    return canvas


def hstack(imgs: Sequence[Image.Image], gap: int = 6) -> Image.Image:
    h = max(i.size[1] for i in imgs)
    W = sum(i.size[0] for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (W, h), WHITE)
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.size[0] + gap
    return out


def pred_items(pred: np.ndarray, m: Match, gt: np.ndarray, keep_pred=None, keep_fn=None):
    """Build full prediction + FN item list for rendering."""
    items = []
    for i, row in enumerate(pred):
        if keep_pred is not None and not keep_pred[i]:
            continue
        items.append((row, GREEN if m.pred_tp[i] else BLUE, False, True))
    for j, row in enumerate(gt):
        if not m.gt_hit[j] and (keep_fn is None or keep_fn[j]):
            items.append((row, RED, True, False))
    return items


# --------------------------------------------------------------- zoom-in inset
def _rect_intersection_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    return max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)


def compute_zoom_roi(
    orig_w: int,
    orig_h: int,
    focus_boxes_orig: np.ndarray,
    avoid_boxes_orig: np.ndarray | None = None,
) -> tuple[tuple[int, int, int, int], str] | None:
    """Find the densest cluster of focus boxes and select the least-occluding corner.

    Returns ((rx1, ry1, rx2, ry2), corner) in original image coordinates,
    where corner is one of 'tl', 'tr', 'bl', 'br'.
    """
    if len(focus_boxes_orig) == 0:
        return None

    win_w = max(80.0, orig_w * 0.24)
    win_h = max(80.0, orig_h * 0.24)
    centers = np.column_stack([
        (focus_boxes_orig[:, 1] + focus_boxes_orig[:, 3]) * 0.5,
        (focus_boxes_orig[:, 2] + focus_boxes_orig[:, 4]) * 0.5,
    ])

    best_indices = [0]
    best_score = (-1, float("inf"))
    for idx in range(len(focus_boxes_orig)):
        cx, cy = centers[idx]
        in_win = np.where(
            (np.abs(centers[:, 0] - cx) <= win_w * 0.5)
            & (np.abs(centers[:, 1] - cy) <= win_h * 0.5)
        )[0]
        if len(in_win) == 0:
            continue
        sub = focus_boxes_orig[in_win]
        span = float((sub[:, 3].max() - sub[:, 1].min()) * (sub[:, 4].max() - sub[:, 2].min()))
        score = (len(in_win), -span)
        if score > best_score:
            best_score = score
            best_indices = in_win.tolist()

    cluster = focus_boxes_orig[best_indices]
    x1, y1 = float(cluster[:, 1].min()), float(cluster[:, 2].min())
    x2, y2 = float(cluster[:, 3].max()), float(cluster[:, 4].max())
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)

    pad_x = max(bw * 0.35, orig_w * 0.03)
    pad_y = max(bh * 0.35, orig_h * 0.03)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    rw = min(orig_w * 0.36, max(orig_w * 0.14, bw + 2.0 * pad_x))
    rh = min(orig_h * 0.36, max(orig_h * 0.14, bh + 2.0 * pad_y))

    # Clamp aspect ratio to avoid extreme slivers
    if rw / max(rh, 1.0) > 2.2:
        rh = min(orig_h * 0.36, rw / 2.2)
    elif rh / max(rw, 1.0) > 2.2:
        rw = min(orig_w * 0.36, rh / 2.2)

    rx1 = int(round(max(0.0, min(orig_w - rw, cx - rw * 0.5))))
    ry1 = int(round(max(0.0, min(orig_h - rh, cy - rh * 0.5))))
    rx2 = int(round(min(float(orig_w), rx1 + rw)))
    ry2 = int(round(min(float(orig_h), ry1 + rh)))
    if rx2 - rx1 < 16 or ry2 - ry1 < 16:
        return None

    roi = (rx1, ry1, rx2, ry2)

    # Pick corner with minimum overlap against ROI, focus boxes, and other visible boxes
    inset_w = orig_w * 0.34
    inset_h = inset_w * ((ry2 - ry1) / max(1, rx2 - rx1))
    if inset_h > orig_h * 0.34:
        inset_h = orig_h * 0.34
        inset_w = inset_h * ((rx2 - rx1) / max(1, ry2 - ry1))
    margin = max(8.0, min(orig_w, orig_h) * 0.015)

    corners = {
        "tl": (margin, margin, margin + inset_w, margin + inset_h),
        "tr": (orig_w - margin - inset_w, margin, orig_w - margin, margin + inset_h),
        "bl": (margin, orig_h - margin - inset_h, margin + inset_w, orig_h - margin),
        "br": (orig_w - margin - inset_w, orig_h - margin - inset_h, orig_w - margin, orig_h - margin),
    }
    best_corner = "tr"
    best_penalty = float("inf")
    for cname, crect in corners.items():
        penalty = _rect_intersection_area(crect, roi) * 10.0
        for row in focus_boxes_orig:
            penalty += _rect_intersection_area(crect, (float(row[1]), float(row[2]), float(row[3]), float(row[4]))) * 3.0
        if avoid_boxes_orig is not None:
            for row in avoid_boxes_orig:
                penalty += _rect_intersection_area(crect, (float(row[1]), float(row[2]), float(row[3]), float(row[4])))
        if penalty < best_penalty:
            best_penalty = penalty
            best_corner = cname

    return roi, best_corner


def _connector_pairs(
    roi_rect: tuple[float, float, float, float],
    inset_rect: tuple[float, float, float, float],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """Choose two clean, non-crossing tangent connector lines between ROI and inset."""
    rx1, ry1, rx2, ry2 = roi_rect
    ix1, iy1, ix2, iy2 = inset_rect
    # Horizontal separation without vertical overlap
    if ix2 < rx1 and not (iy2 < ry1 or iy1 > ry2):
        return [((ix2, iy1), (rx1, ry1)), ((ix2, iy2), (rx1, ry2))]
    if rx2 < ix1 and not (iy2 < ry1 or iy1 > ry2):
        return [((rx2, ry1), (ix1, iy1)), ((rx2, ry2), (ix1, iy2))]
    # Vertical separation without horizontal overlap
    if iy2 < ry1 and not (ix2 < rx1 or ix1 > rx2):
        return [((ix1, iy2), (rx1, ry1)), ((ix2, iy2), (rx2, ry1))]
    if ry2 < iy1 and not (ix2 < rx1 or ix1 > rx2):
        return [((rx1, ry2), (ix1, iy1)), ((rx2, ry2), (ix2, iy1))]
    # Diagonal separation: connect opposite tangent corners so lines form a clean cone
    icx, icy = (ix1 + ix2) * 0.5, (iy1 + iy2) * 0.5
    rcx, rcy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
    if (rcx - icx) * (rcy - icy) >= 0:
        return [((ix2, iy1), (rx2, ry1)), ((ix1, iy2), (rx1, ry2))]
    return [((ix1, iy1), (rx1, ry1)), ((ix2, iy2), (rx2, ry2))]


def apply_zoom_inset(
    panel: Image.Image,
    base_orig: Image.Image,
    scale: float,
    items_orig: Sequence[tuple[np.ndarray, tuple[int, int, int], bool, bool]],
    roi_orig: tuple[int, int, int, int],
    corner: str,
    names: list[str] | None,
    lw: int,
    small_font,
    show_label: bool = True,
    show_conf: bool = True,
) -> Image.Image:
    """Overlay a high-resolution zoomed crop inset and ROI callout lines onto `panel`."""
    out = panel.copy()
    pw, ph = out.size
    rx1, ry1, rx2, ry2 = roi_orig
    roi_w, roi_h = max(1, rx2 - rx1), max(1, ry2 - ry1)

    # Target inset dimensions (~34% of panel, preserving ROI aspect ratio)
    max_iw, max_ih = int(round(pw * 0.34)), int(round(ph * 0.34))
    zoom = min(max_iw / roi_w, max_ih / roi_h)
    zoom = max(zoom, scale * 1.5)
    iw = max(32, min(max_iw, int(round(roi_w * zoom))))
    ih = max(32, min(max_ih, int(round(roi_h * zoom))))
    zx = iw / roi_w
    zy = ih / roi_h

    crop = base_orig.crop((rx1, ry1, rx2, ry2)).resize((iw, ih), Image.Resampling.LANCZOS)

    # Remap intersecting items into inset coordinates and draw sharply
    inset_items = []
    for row, color, dashed, item_show_conf in items_orig:
        bx1, by1, bx2, by2 = float(row[1]), float(row[2]), float(row[3]), float(row[4])
        if bx2 <= rx1 or bx1 >= rx2 or by2 <= ry1 or by1 >= ry2:
            continue
        mapped = row.copy()
        mapped[1] = max(0.0, (bx1 - rx1) * zx)
        mapped[2] = max(0.0, (by1 - ry1) * zy)
        mapped[3] = min(float(iw - 1), (bx2 - rx1) * zx)
        mapped[4] = min(float(ih - 1), (by2 - ry1) * zy)
        inset_items.append((mapped, color, dashed, item_show_conf))

    draw_boxes(crop, inset_items, names, max(2, lw), small_font, show_label=show_label, show_conf=show_conf)

    margin = max(8, int(round(min(pw, ph) * 0.015)))
    if corner == "tl":
        ix, iy = margin, margin
    elif corner == "tr":
        ix, iy = pw - margin - iw, margin
    elif corner == "bl":
        ix, iy = margin, ph - margin - ih
    else:
        ix, iy = pw - margin - iw, ph - margin - ih

    # Draw ROI box on main panel
    prx1, pry1, prx2, pry2 = rx1 * scale, ry1 * scale, rx2 * scale, ry2 * scale
    d = ImageDraw.Draw(out)
    roi_lw = max(2, lw)
    d.rectangle((prx1 - 1, pry1 - 1, prx2 + 1, pry2 + 1), outline=WHITE, width=roi_lw + 2)
    d.rectangle((prx1, pry1, prx2, pry2), outline=CYAN, width=roi_lw)

    # Draw clean non-crossing connector lines between ROI and inset
    for p0, p1 in _connector_pairs((prx1, pry1, prx2, pry2), (float(ix), float(iy), float(ix + iw), float(iy + ih))):
        dashed_line(d, p0, p1, CYAN, width=max(1, roi_lw - 1), dash=6)

    # Paste inset with double frame
    out.paste(crop, (ix, iy))
    d.rectangle((ix - 2, iy - 2, ix + iw + 2, iy + ih + 2), outline=WHITE, width=roi_lw + 2)
    d.rectangle((ix, iy, ix + iw, iy + ih), outline=CYAN, width=roi_lw)
    return out


# --------------------------------------------------------------- sample render
def render_sample(
    row: dict,
    folder: Path,
    *,
    gt: np.ndarray,
    b_pred: np.ndarray,
    w_pred: np.ndarray,
    mb: Match,
    mw: Match,
    sb: SubsetStats,
    sw: SubsetStats,
    diff: DiffMasks,
    nb: str,
    nw: str,
    names: list[str] | None,
    max_side: int,
    diff_mode: str = "keep-tp",
    mode: str = "improvement",
    show_label: bool = True,
    show_conf: bool = True,
    show_bars: bool = True,
    zoom_inset: bool = False,
) -> None:
    """Render all per-sample images and metadata/prediction text files into `folder`."""
    p = Path(row["image"])
    base_orig = Image.open(p).convert("RGB")
    orig_w, orig_h = base_orig.size
    s = min(1.0, max_side / max(orig_w, orig_h)) if max_side > 0 else 1.0
    base = base_orig.resize((round(orig_w * s), round(orig_h * s)), Image.Resampling.LANCZOS) if s < 1.0 else base_orig.copy()

    def scale_boxes(a: np.ndarray) -> np.ndarray:
        out = a.copy()
        if len(out):
            out[:, 1:5] *= s
        return out

    g_s, b_s, w_s = scale_boxes(gt), scale_boxes(b_pred), scale_boxes(w_pred)
    lw = max(2, round(max(base.size) / 500))
    font = load_font(max(16, round(base.size[0] / 45)))
    small = load_font(max(12, round(base.size[0] / 70)))
    folder.mkdir(parents=True, exist_ok=True)

    # Active masks for display (when --scale is active, focus on boxes in that scale)
    gt_idx = np.where(sb.gt_mask)[0]
    gt_items_s = [(g_s[j], YELLOW, False, False) for j in gt_idx]
    gt_items_orig = [(gt[j], YELLOW, False, False) for j in gt_idx]

    gt_raw = draw_boxes(base.copy(), gt_items_s, names, lw, small, show_label=show_label, show_conf=False)
    b_raw = draw_boxes(
        base.copy(),
        pred_items(b_s, mb, g_s, keep_pred=sb.pred_mask, keep_fn=sb.gt_mask),
        names,
        lw,
        small,
        show_label=show_label,
        show_conf=show_conf,
    )
    w_raw = draw_boxes(
        base.copy(),
        pred_items(w_s, mw, g_s, keep_pred=sw.pred_mask, keep_fn=sw.gt_mask),
        names,
        lw,
        small,
        show_label=show_label,
        show_conf=show_conf,
    )

    t_gt = f"Ground Truth ({sb.n_gt})"
    t_b = f"Better: {nb}  P={sb.p:.2f} R={sb.r:.2f} F1={sb.f1:.2f}"
    t_w = f"Worse: {nw}  P={sw.p:.2f} R={sw.r:.2f} F1={sw.f1:.2f}"

    add_bars(gt_raw, t_gt, True, font, show_bars=show_bars).save(folder / "ground_truth.jpg", quality=92)
    add_bars(b_raw, t_b, True, font, show_bars=show_bars).save(folder / "model_better.jpg", quality=92)
    add_bars(w_raw, t_w, True, font, show_bars=show_bars).save(folder / "model_worse.jpg", quality=92)

    gt_panel = add_bars(gt_raw, t_gt, False, font, show_bars=show_bars)
    add_bars(
        hstack([
            gt_panel,
            add_bars(b_raw, t_b, False, font, show_bars=show_bars),
            add_bars(w_raw, t_w, False, font, show_bars=show_bars),
        ]),
        "",
        True,
        font,
        show_bars=show_bars,
    ).save(folder / "side_by_side.jpg", quality=92)

    # Difference panel (improvements or regressions)
    keep_tp = (diff_mode == "keep-tp")
    if mode == "regression":
        b_tp_mask = diff.b_common_tp if keep_tp else np.zeros(len(b_pred), dtype=bool)
        w_tp_mask = (diff.w_common_tp | diff.w_new_miss_tp) if keep_tp else diff.w_new_miss_tp

        b_diff_items_s = [(b_s[i], GREEN, False, True) for i in np.where(b_tp_mask)[0]]
        b_diff_items_s += [(b_s[i], BLUE, False, True) for i in np.where(diff.new_fp)[0]]
        b_diff_items_s += [(g_s[j], RED, True, False) for j in np.where(diff.new_miss_gt)[0]]

        b_diff_items_orig = [(b_pred[i], GREEN, False, True) for i in np.where(b_tp_mask)[0]]
        b_diff_items_orig += [(b_pred[i], BLUE, False, True) for i in np.where(diff.new_fp)[0]]
        b_diff_items_orig += [(gt[j], RED, True, False) for j in np.where(diff.new_miss_gt)[0]]

        w_diff_items_s = [(w_s[i], GREEN, False, True) for i in np.where(w_tp_mask)[0]]
        w_diff_items_orig = [(w_pred[i], GREEN, False, True) for i in np.where(w_tp_mask)[0]]

        focus_parts = [gt[diff.new_miss_gt], b_pred[diff.new_fp]]
        t_b_diff = f"Better: {nb}  (-{int(diff.new_miss_gt.sum())} new miss, +{int(diff.new_fp.sum())} new FP)"
        t_w_diff = f"Worse: {nw}  ({'TPs + baseline hits' if keep_tp else 'baseline hits missed by better'})"
        diff_filename = "side_by_side_regressions.jpg"
    else:
        b_tp_mask = (diff.b_common_tp | diff.b_fixed_tp) if keep_tp else diff.b_fixed_tp
        w_tp_mask = diff.w_common_tp if keep_tp else np.zeros(len(w_pred), dtype=bool)

        b_diff_items_s = [(b_s[i], GREEN, False, True) for i in np.where(b_tp_mask)[0]]
        b_diff_items_orig = [(b_pred[i], GREEN, False, True) for i in np.where(b_tp_mask)[0]]

        w_diff_items_s = [(w_s[i], GREEN, False, True) for i in np.where(w_tp_mask)[0]]
        w_diff_items_s += [(w_s[i], BLUE, False, True) for i in np.where(diff.removed_fp)[0]]
        w_diff_items_s += [(g_s[j], RED, True, False) for j in np.where(diff.fixed_gt)[0]]

        w_diff_items_orig = [(w_pred[i], GREEN, False, True) for i in np.where(w_tp_mask)[0]]
        w_diff_items_orig += [(w_pred[i], BLUE, False, True) for i in np.where(diff.removed_fp)[0]]
        w_diff_items_orig += [(gt[j], RED, True, False) for j in np.where(diff.fixed_gt)[0]]

        focus_parts = [gt[diff.fixed_gt], w_pred[diff.removed_fp]]
        t_b_diff = f"Better: {nb}  (+{int(diff.fixed_gt.sum())} recovered GT, -{int(diff.removed_fp.sum())} FP)"
        t_w_diff = f"Worse: {nw}  ({'shared TP + differences' if keep_tp else 'only the boxes that differ'})"
        diff_filename = "side_by_side_improvements.jpg"

    gt_diff_raw = gt_raw.copy()
    b_diff_raw = draw_boxes(base.copy(), b_diff_items_s, names, lw, small, show_label=show_label, show_conf=show_conf)
    w_diff_raw = draw_boxes(base.copy(), w_diff_items_s, names, lw, small, show_label=show_label, show_conf=show_conf)

    if zoom_inset:
        non_empty = [arr for arr in focus_parts if len(arr)]
        focus_boxes = np.vstack(non_empty) if non_empty else np.zeros((0, 6), dtype=float)
        avoid_parts = [arr for arr in (gt[sb.gt_mask], b_pred[sb.pred_mask], w_pred[sw.pred_mask]) if len(arr)]
        avoid_boxes = np.vstack(avoid_parts) if avoid_parts else None
        roi_info = compute_zoom_roi(orig_w, orig_h, focus_boxes, avoid_boxes_orig=avoid_boxes)
        if roi_info is not None:
            roi_orig, corner = roi_info
            gt_diff_raw = apply_zoom_inset(
                gt_diff_raw, base_orig, s, gt_items_orig, roi_orig, corner, names, lw, small,
                show_label=show_label, show_conf=False,
            )
            b_diff_raw = apply_zoom_inset(
                b_diff_raw, base_orig, s, b_diff_items_orig, roi_orig, corner, names, lw, small,
                show_label=show_label, show_conf=show_conf,
            )
            w_diff_raw = apply_zoom_inset(
                w_diff_raw, base_orig, s, w_diff_items_orig, roi_orig, corner, names, lw, small,
                show_label=show_label, show_conf=show_conf,
            )

    add_bars(
        hstack([
            add_bars(gt_diff_raw, t_gt, False, font, show_bars=show_bars),
            add_bars(b_diff_raw, t_b_diff, False, font, show_bars=show_bars),
            add_bars(w_diff_raw, t_w_diff, False, font, show_bars=show_bars),
        ]),
        "",
        True,
        font,
        show_bars=show_bars,
    ).save(folder / diff_filename, quality=92)

    # Save YOLO-format predictions for downstream reuse / custom plotting
    write_yolo_txt(folder / "model_better.txt", b_pred, orig_w, orig_h, with_conf=True)
    write_yolo_txt(folder / "model_worse.txt", w_pred, orig_w, orig_h, with_conf=True)

    # Save per-image evaluation statistics
    (folder / "stats.txt").write_text(
        f"image: {p}\n"
        f"size: {orig_w}x{orig_h}\n"
        f"n_gt: {row['n_gt']}\n\n"
        f"[better] {nb}\n"
        f"TP: {sb.tp}\nFP: {sb.fp}\nFN: {sb.fn}\n"
        f"precision: {sb.p:.4f}\nrecall: {sb.r:.4f}\nf1: {sb.f1:.4f}\n\n"
        f"[worse] {nw}\n"
        f"TP: {sw.tp}\nFP: {sw.fp}\nFN: {sw.fn}\n"
        f"precision: {sw.p:.4f}\nrecall: {sw.r:.4f}\nf1: {sw.f1:.4f}\n\n"
        f"[deltas]\n"
        f"delta_f1: {row['d_f1']:+.4f}\n"
        f"delta_recall: {row['d_recall']:+.4f}\n"
        f"delta_precision: {row['d_precision']:+.4f}\n"
        f"recovered_gt: {row['fixed_fn']}\n"
        f"new_misses: {row['new_fn']}\n"
        f"fp_reduction: {row['d_fp']}\n"
        f"removed_fp: {int(diff.removed_fp.sum())}\n"
        f"new_fp: {int(diff.new_fp.sum())}\n",
        encoding="utf-8",
    )

    (folder / "source.txt").write_text(
        f"filename: {p.name}\n"
        f"path: {p}\n"
        f"size: {orig_w}x{orig_h}\n"
        f"n_gt: {row['n_gt']}\n"
        f"delta_f1: {row['d_f1']:+.4f}\n"
        f"delta_recall: {row['d_recall']:+.4f}\n"
        f"delta_precision: {row['d_precision']:+.4f}\n"
        f"recovered_gt: {row['fixed_fn']}\n"
        f"new_misses: {row['new_fn']}\n"
        f"fp_reduction: {row['d_fp']}\n",
        encoding="utf-8",
    )
