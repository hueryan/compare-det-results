"""Publication-grade dual-layer renderer and classic debug visualizer."""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .io_utils import ModelSpec, write_yolo_txt
from .matching import CalloutBox, DiffMasks, Match, SubsetStats

# Base & debug palette
YELLOW = (255, 215, 0)
GREEN = (32, 185, 72)
RED = (225, 32, 32)
BLUE = (30, 110, 235)
ORANGE = (238, 132, 0)
PURPLE = (165, 42, 210)
CYAN = (0, 200, 235)
TEAL = (14, 158, 152)
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
DARK_TEXT = (25, 25, 25)
GOLD_BADGE = (255, 214, 10)

# Academic multi-class palette deliberately avoiding pure red so red stays reserved for diff callouts
ACADEMIC_CLASS_PALETTE = (
    (30, 110, 235),   # royal blue
    (0, 168, 150),    # teal
    (46, 160, 67),    # emerald
    (112, 87, 255),   # indigo-violet
    (0, 150, 199),    # cerulean
    (140, 158, 30),   # olive
    (67, 97, 238),    # cobalt
    (22, 138, 173),   # deep cyan
    (114, 9, 183),    # violet
    (56, 176, 0),     # leaf green
)

_SANS_FONT_CANDIDATES = (
    "Arial Bold.ttf",
    "arialbd.ttf",
    "DejaVuSans-Bold.ttf",
    "Arial.ttf",
    "arial.ttf",
    "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)

_SERIF_REGULAR_CANDIDATES = (
    "times.ttf",
    "Times New Roman.ttf",
    "LiberationSerif-Regular.ttf",
    "DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/System/Library/Fonts/Times.ttc",
)

_SERIF_BOLD_CANDIDATES = (
    "timesbd.ttf",
    "Times New Roman Bold.ttf",
    "LiberationSerif-Bold.ttf",
    "DejaVuSerif-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf",
    "/System/Library/Fonts/Times.ttc",
)


def load_font(size: int, *, serif: bool = False, bold: bool = True):
    """Load a TrueType font across Windows/Linux/macOS with safe Pillow fallback."""
    size = max(10, int(size))
    if serif:
        candidates = _SERIF_BOLD_CANDIDATES if bold else _SERIF_REGULAR_CANDIDATES
    else:
        candidates = _SANS_FONT_CANDIDATES
    for name in (*candidates, *_SANS_FONT_CANDIDATES):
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


def det_color_for_class(cls_id: int, det_color: str = "blue") -> tuple[int, int, int]:
    """Return RGB color for normal detection boxes according to `--det-color`."""
    if det_color == "blue":
        return BLUE
    if det_color == "green":
        return GREEN
    if det_color == "teal":
        return TEAL
    if det_color == "by-class":
        return ACADEMIC_CLASS_PALETTE[int(cls_id) % len(ACADEMIC_CLASS_PALETTE)]
    return BLUE


def callout_color_for_kind(kind: str, callout_style: str = "red") -> tuple[int, int, int]:
    """Return RGB highlight color for a difference callout."""
    if callout_style in ("red", "circle"):
        return RED
    if kind == "fp":
        return ORANGE
    if kind == "miscls":
        return PURPLE
    return RED


def callout_short_text(kind: str) -> str:
    if kind == "fp":
        return "FP"
    if kind == "miscls":
        return "Miscls"
    return "Missed"


# ------------------------------------------------------------ basic primitives
def dashed_line(
    d: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[int, int, int],
    width: int,
    dash: int = 8,
) -> None:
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


def dashed_rect(
    d: ImageDraw.ImageDraw,
    box: tuple[float, float, float, float],
    color: tuple[int, int, int],
    width: int,
    dash: int = 8,
) -> None:
    x1, y1, x2, y2 = box
    for p0, p1 in (
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ):
        dashed_line(d, p0, p1, color, width, dash=dash)


def draw_outlined_text(
    d: ImageDraw.ImageDraw,
    xy: tuple[float, float],
    text: str,
    fill: tuple[int, int, int],
    font,
    stroke_color: tuple[int, int, int] = BLACK,
    stroke_width: int = 2,
) -> None:
    """Draw crisp floating text with a subtle outline halo (no bulky fill box)."""
    x, y = xy
    try:
        d.text((x, y), text, fill=fill, font=font, stroke_width=stroke_width, stroke_fill=stroke_color)
    except TypeError:
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx or dy:
                    d.text((x + dx, y + dy), text, fill=stroke_color, font=font)
        d.text((x, y), text, fill=fill, font=font)


def draw_boxes(
    img: Image.Image,
    items: Sequence[tuple[np.ndarray, tuple[int, int, int], bool, bool]],
    names: list[str] | None,
    lw: int,
    font,
    *,
    show_label: bool = True,
    show_conf: bool = True,
    label_style: str = "pill",
    show_class_name: bool = True,
) -> Image.Image:
    """Draw boxes onto `img`.

    `label_style`:
      - 'outline': crisp floating outlined text (minimal occlusion, SCI paper style)
      - 'pill': compact solid/rounded label pill
      - 'none': no text
    """
    d = ImageDraw.Draw(img)
    W, H = img.size
    eff_show_label = show_label and (label_style != "none")

    for row, color, dashed, item_show_conf in items:
        c, x1, y1, x2, y2, conf = row
        box = (float(x1), float(y1), float(x2), float(y2))
        if dashed:
            dashed_rect(d, box, color, lw)
        else:
            d.rectangle(box, outline=color, width=lw)

        if not eff_show_label:
            continue

        parts = []
        if show_class_name:
            parts.append(names[int(c)] if names and 0 <= int(c) < len(names) else str(int(c)))
        if show_conf and item_show_conf:
            parts.append(f"{conf:.2f}")
        label = " ".join(parts).strip()
        if not label:
            continue

        tb = d.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0] + 4, tb[3] - tb[1] + 4
        tx = max(1.0, min(float(x1), max(1.0, W - tw - 1)))
        ty = y1 - th - 1 if y1 - th - 1 >= 0 else min(float(y1) + 1, max(1.0, H - th - 1))

        if label_style == "outline":
            # Crisp floating text directly above box, matching SCI agricultural papers
            draw_outlined_text(d, (tx + 1, ty), label, fill=WHITE, font=font, stroke_color=BLACK, stroke_width=2)
        else:
            d.rectangle((tx, ty, tx + tw, ty + th), fill=color)
            text_col = BLACK if color == YELLOW else WHITE
            d.text((tx + 2, ty + 1), label, fill=text_col, font=font)
    return img


def draw_callouts(
    img: Image.Image,
    callouts: Sequence[CalloutBox],
    *,
    model_name: str,
    is_ours: bool,
    is_gt: bool = False,
    scale: float = 1.0,
    callout_style: str = "red",
    callout_tag: str = "number",
    ours_callout_color: str = "red",
    lw: int = 3,
    badge_font=None,
) -> Image.Image:
    """Overlay publication-grade difference highlights (red box / circle + badge or arrow)."""
    if not callouts:
        return img
    d = ImageDraw.Draw(img)
    W, H = img.size
    if badge_font is None:
        badge_font = load_font(max(13, round(W / 48)), serif=False, bold=True)

    pad = max(5.0, lw * 2.2)
    halo_w = lw + 2

    for c in callouts:
        # Decide whether this callout is highlighted on this panel
        is_error_here = model_name in c.affected_models
        if not is_error_here and not is_ours and not is_gt:
            continue

        x1 = max(2.0, c.box_xyxy[0] * scale - pad)
        y1 = max(2.0, c.box_xyxy[1] * scale - pad)
        x2 = min(float(W - 2), c.box_xyxy[2] * scale + pad)
        y2 = min(float(H - 2), c.box_xyxy[3] * scale + pad)
        rect = (x1, y1, x2, y2)

        base_col = callout_color_for_kind(c.kind, callout_style=callout_style)
        if is_ours and not is_error_here and ours_callout_color == "green":
            col = GREEN
        else:
            col = base_col

        dashed = (not is_error_here) or (callout_style == "typed")

        if callout_style == "circle":
            # Crisp ellipse/circle callout with white outer halo
            ep = max(4.0, min(x2 - x1, y2 - y1) * 0.16)
            ell = (max(2.0, x1 - ep), max(2.0, y1 - ep), min(float(W - 2), x2 + ep), min(float(H - 2), y2 + ep))
            d.ellipse((ell[0] - 1, ell[1] - 1, ell[2] + 1, ell[3] + 1), outline=WHITE, width=halo_w)
            d.ellipse(ell, outline=col, width=lw)
        else:
            # Double-stroked crisp callout box (white halo + bold red/typed stroke)
            if dashed:
                dashed_rect(d, (x1 - 1, y1 - 1, x2 + 1, y2 + 1), WHITE, width=halo_w, dash=8)
                dashed_rect(d, rect, col, width=lw, dash=8)
            else:
                try:
                    r_rad = max(3, lw * 2)
                    d.rounded_rectangle((x1 - 1, y1 - 1, x2 + 1, y2 + 1), radius=r_rad, outline=WHITE, width=halo_w)
                    d.rounded_rectangle(rect, radius=r_rad, outline=col, width=lw)
                except AttributeError:
                    d.rectangle((x1 - 1, y1 - 1, x2 + 1, y2 + 1), outline=WHITE, width=halo_w)
                    d.rectangle(rect, outline=col, width=lw)

        # Optional badge / text annotation
        if callout_tag == "number":
            tag_txt = str(c.index)
            tb = d.textbbox((0, 0), tag_txt, font=badge_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            rad = max(tw, th) * 0.68 + 3
            cx = max(rad + 2, min(W - rad - 2, x1 + rad * 0.5))
            cy = max(rad + 2, min(H - rad - 2, y1 - rad * 0.45))
            d.ellipse((cx - rad - 1, cy - rad - 1, cx + rad + 1, cy + rad + 1), fill=WHITE)
            d.ellipse((cx - rad, cy - rad, cx + rad, cy + rad), fill=col)
            d.text((cx - tw * 0.5, cy - th * 0.62), tag_txt, fill=WHITE, font=badge_font)
        elif callout_tag == "arrow" and is_error_here:
            tag_txt = callout_short_text(c.kind)
            tb = d.textbbox((0, 0), tag_txt, font=badge_font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            # Place short crisp label just above/below box with pointing arrow
            above = y1 > th + 22
            ty = y1 - th - 16 if above else min(float(H - th - 4), y2 + 14)
            tx = max(4.0, min(float(W - tw - 6), (x1 + x2 - tw) * 0.5))
            start_pt = (tx + tw * 0.5, ty + th + 2 if above else ty - 2)
            end_pt = ((x1 + x2) * 0.5, y1 - 2 if above else y2 + 2)
            d.line([start_pt, end_pt], fill=WHITE, width=lw + 2)
            d.line([start_pt, end_pt], fill=col, width=max(2, lw))
            draw_outlined_text(d, (tx, ty), tag_txt, fill=col, font=badge_font, stroke_color=WHITE, stroke_width=2)

    return img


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
    """Find the densest cluster of focus boxes and select the least-occluding corner."""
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

    pad_x = max(bw * 0.40, orig_w * 0.035)
    pad_y = max(bh * 0.40, orig_h * 0.035)
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    rw = min(orig_w * 0.36, max(orig_w * 0.16, bw + 2.0 * pad_x))
    rh = min(orig_h * 0.36, max(orig_h * 0.16, bh + 2.0 * pad_y))

    if rw / max(rh, 1.0) > 2.0:
        rh = min(orig_h * 0.36, rw / 2.0)
    elif rh / max(rw, 1.0) > 2.0:
        rw = min(orig_w * 0.36, rh / 2.0)

    rx1 = int(round(max(0.0, min(orig_w - rw, cx - rw * 0.5))))
    ry1 = int(round(max(0.0, min(orig_h - rh, cy - rh * 0.5))))
    rx2 = int(round(min(float(orig_w), rx1 + rw)))
    ry2 = int(round(min(float(orig_h), ry1 + rh)))
    if rx2 - rx1 < 16 or ry2 - ry1 < 16:
        return None

    roi = (rx1, ry1, rx2, ry2)

    inset_w = orig_w * 0.38
    inset_h = inset_w * ((ry2 - ry1) / max(1, rx2 - rx1))
    if inset_h > orig_h * 0.38:
        inset_h = orig_h * 0.38
        inset_w = inset_h * ((rx2 - rx1) / max(1, ry2 - ry1))
    margin = max(10.0, min(orig_w, orig_h) * 0.02)
    buf = max(14.0, min(orig_w, orig_h) * 0.03)

    corners = {
        "tl": (margin, margin, margin + inset_w, margin + inset_h),
        "tr": (orig_w - margin - inset_w, margin, orig_w - margin, margin + inset_h),
        "bl": (margin, orig_h - margin - inset_h, margin + inset_w, orig_h - margin),
        "br": (orig_w - margin - inset_w, orig_h - margin - inset_h, orig_w - margin, orig_h - margin),
    }
    best_corner = "br"
    best_penalty = float("inf")
    for cname, crect in corners.items():
        padded_c = (crect[0] - buf, crect[1] - buf, crect[2] + buf, crect[3] + buf)
        penalty = _rect_intersection_area(padded_c, roi) * 10.0
        for row in focus_boxes_orig:
            penalty += _rect_intersection_area(padded_c, (float(row[1]), float(row[2]), float(row[3]), float(row[4]))) * 3.0
        if avoid_boxes_orig is not None:
            for row in avoid_boxes_orig:
                penalty += _rect_intersection_area(padded_c, (float(row[1]), float(row[2]), float(row[3]), float(row[4])))
        if penalty < best_penalty:
            best_penalty = penalty
            best_corner = cname

    return roi, best_corner


def _connector_pairs(
    roi_rect: tuple[float, float, float, float],
    inset_rect: tuple[float, float, float, float],
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    rx1, ry1, rx2, ry2 = roi_rect
    ix1, iy1, ix2, iy2 = inset_rect
    if ix2 < rx1 and not (iy2 < ry1 or iy1 > ry2):
        return [((ix2, iy1), (rx1, ry1)), ((ix2, iy2), (rx1, ry2))]
    if rx2 < ix1 and not (iy2 < ry1 or iy1 > ry2):
        return [((rx2, ry1), (ix1, iy1)), ((rx2, ry2), (ix1, iy2))]
    if iy2 < ry1 and not (ix2 < rx1 or ix1 > rx2):
        return [((ix1, iy2), (rx1, ry1)), ((ix2, iy2), (rx2, ry1))]
    if ry2 < iy1 and not (ix2 < rx1 or ix1 > rx2):
        return [((rx1, ry2), (ix1, iy1)), ((rx2, ry2), (ix2, iy1))]
    icx, icy = (ix1 + ix2) * 0.5, (iy1 + iy2) * 0.5
    rcx, rcy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
    if (rcx - icx) * (rcy - icy) >= 0:
        return [((ix2, iy1), (rx2, ry1)), ((ix1, iy2), (rx1, ry2))]
    return [((ix1, iy1), (rx1, ry1)), ((ix2, iy2), (rx2, ry2))]


def render_zoom_crop(
    base_orig: Image.Image,
    items_orig: Sequence[tuple[np.ndarray, tuple[int, int, int], bool, bool]],
    roi_orig: tuple[int, int, int, int],
    target_size: tuple[int, int],
    *,
    names: list[str] | None,
    lw: int,
    font,
    show_label: bool = True,
    show_conf: bool = True,
    label_style: str = "outline",
    show_class_name: bool = True,
    callouts: Sequence[CalloutBox] = (),
    model_name: str = "",
    is_ours: bool = False,
    is_gt: bool = False,
    callout_style: str = "red",
    callout_tag: str = "none",
    ours_callout_color: str = "red",
) -> Image.Image:
    """Crop `base_orig` at `roi_orig`, resize to `target_size`, and render crisp boxes & callouts."""
    rx1, ry1, rx2, ry2 = roi_orig
    roi_w, roi_h = max(1, rx2 - rx1), max(1, ry2 - ry1)
    iw, ih = target_size
    zx, zy = iw / roi_w, ih / roi_h

    crop = base_orig.crop((rx1, ry1, rx2, ry2)).resize((iw, ih), Image.Resampling.LANCZOS)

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

    draw_boxes(
        crop,
        inset_items,
        names,
        max(2, lw),
        font,
        show_label=show_label,
        show_conf=show_conf,
        label_style=label_style,
        show_class_name=show_class_name,
    )

    if callouts:
        mapped_callouts = []
        for c in callouts:
            cx1, cy1, cx2, cy2 = c.box_xyxy
            if cx2 <= rx1 or cx1 >= rx2 or cy2 <= ry1 or cy1 >= ry2:
                continue
            mapped_callouts.append(
                CalloutBox(
                    index=c.index,
                    box_xyxy=(
                        max(2.0, (cx1 - rx1) * zx),
                        max(2.0, (cy1 - ry1) * zy),
                        min(float(iw - 2), (cx2 - rx1) * zx),
                        min(float(ih - 2), (cy2 - ry1) * zy),
                    ),
                    kind=c.kind,
                    affected_models=c.affected_models,
                    priority=c.priority,
                    gt_idx=c.gt_idx,
                )
            )
        draw_callouts(
            crop,
            mapped_callouts,
            model_name=model_name,
            is_ours=is_ours,
            is_gt=is_gt,
            scale=1.0,
            callout_style=callout_style,
            callout_tag=callout_tag,
            ours_callout_color=ours_callout_color,
            lw=max(2, lw),
            badge_font=font,
        )
    return crop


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
    *,
    show_label: bool = True,
    show_conf: bool = True,
    label_style: str = "outline",
    show_class_name: bool = True,
    accent_color: tuple[int, int, int] = YELLOW,
    callouts: Sequence[CalloutBox] = (),
    model_name: str = "",
    is_ours: bool = False,
    is_gt: bool = False,
    callout_style: str = "red",
    callout_tag: str = "none",
    ours_callout_color: str = "red",
) -> Image.Image:
    """Overlay a high-resolution zoomed crop inset and dashed ROI callout lines (AIIA Fig. 16 style)."""
    out = panel.copy()
    pw, ph = out.size
    rx1, ry1, rx2, ry2 = roi_orig
    roi_w, roi_h = max(1, rx2 - rx1), max(1, ry2 - ry1)

    max_iw, max_ih = int(round(pw * 0.36)), int(round(ph * 0.36))
    zoom = max(scale * 1.5, min(max_iw / roi_w, max_ih / roi_h))
    iw = max(36, min(max_iw, int(round(roi_w * zoom))))
    ih = max(36, min(max_ih, int(round(roi_h * zoom))))

    crop = render_zoom_crop(
        base_orig,
        items_orig,
        roi_orig,
        (iw, ih),
        names=names,
        lw=lw,
        font=small_font,
        show_label=show_label,
        show_conf=show_conf,
        label_style=label_style,
        show_class_name=show_class_name,
        callouts=callouts,
        model_name=model_name,
        is_ours=is_ours,
        is_gt=is_gt,
        callout_style=callout_style,
        callout_tag=callout_tag,
        ours_callout_color=ours_callout_color,
    )

    margin = max(8, int(round(min(pw, ph) * 0.015)))
    if corner == "tl":
        ix, iy = margin, margin
    elif corner == "tr":
        ix, iy = pw - margin - iw, margin
    elif corner == "bl":
        ix, iy = margin, ph - margin - ih
    else:
        ix, iy = pw - margin - iw, ph - margin - ih

    prx1, pry1, prx2, pry2 = rx1 * scale, ry1 * scale, rx2 * scale, ry2 * scale
    d = ImageDraw.Draw(out)
    roi_lw = max(2, lw)
    dashed_rect(d, (prx1 - 1, pry1 - 1, prx2 + 1, pry2 + 1), WHITE, width=roi_lw + 1, dash=7)
    dashed_rect(d, (prx1, pry1, prx2, pry2), accent_color, width=roi_lw, dash=7)

    for p0, p1 in _connector_pairs((prx1, pry1, prx2, pry2), (float(ix), float(iy), float(ix + iw), float(iy + ih))):
        dashed_line(d, p0, p1, accent_color, width=max(1, roi_lw - 1), dash=6)

    out.paste(crop, (ix, iy))
    d.rectangle((ix - 2, iy - 2, ix + iw + 2, iy + ih + 2), outline=WHITE, width=roi_lw + 1)
    dashed_rect(d, (ix, iy, ix + iw, iy + ih), accent_color, width=roi_lw, dash=7)
    return out


def attach_zoom_strip_below(
    panel: Image.Image,
    base_orig: Image.Image,
    scale: float,
    items_orig: Sequence[tuple[np.ndarray, tuple[int, int, int], bool, bool]],
    roi_orig: tuple[int, int, int, int],
    names: list[str] | None,
    lw: int,
    small_font,
    *,
    show_label: bool = True,
    show_conf: bool = True,
    label_style: str = "outline",
    show_class_name: bool = True,
    accent_color: tuple[int, int, int] = YELLOW,
    callouts: Sequence[CalloutBox] = (),
    model_name: str = "",
    is_ours: bool = False,
    is_gt: bool = False,
    callout_style: str = "red",
    callout_tag: str = "none",
    ours_callout_color: str = "red",
    strip_height_ratio: float = 0.42,
) -> Image.Image:
    """Attach a zero-occlusion zoomed crop strip directly beneath `panel` (COMPAG Fig. 10 style)."""
    pw, ph = panel.size
    rx1, ry1, rx2, ry2 = roi_orig
    sh = max(60, int(round(ph * strip_height_ratio)))
    gap = max(4, round(ph * 0.012))

    # Adjust ROI aspect ratio gently to match strip aspect ratio (pw x sh) without distortion
    target_ar = pw / max(1, sh)
    cx, cy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
    rw, rh = float(rx2 - rx1), float(ry2 - ry1)
    orig_w, orig_h = base_orig.size
    if rw / max(1.0, rh) < target_ar:
        rw = min(float(orig_w), rh * target_ar)
    else:
        rh = min(float(orig_h), rw / target_ar)
    ax1 = int(round(max(0.0, min(orig_w - rw, cx - rw * 0.5))))
    ay1 = int(round(max(0.0, min(orig_h - rh, cy - rh * 0.5))))
    ax2 = int(round(min(float(orig_w), ax1 + rw)))
    ay2 = int(round(min(float(orig_h), ay1 + rh)))
    adj_roi = (ax1, ay1, ax2, ay2)

    strip = render_zoom_crop(
        base_orig,
        items_orig,
        adj_roi,
        (pw, sh),
        names=names,
        lw=lw,
        font=small_font,
        show_label=show_label,
        show_conf=show_conf,
        label_style=label_style,
        show_class_name=show_class_name,
        callouts=callouts,
        model_name=model_name,
        is_ours=is_ours,
        is_gt=is_gt,
        callout_style=callout_style,
        callout_tag=callout_tag,
        ours_callout_color=ours_callout_color,
    )

    canvas = Image.new("RGB", (pw, ph + gap + sh), WHITE)
    canvas.paste(panel, (0, 0))
    canvas.paste(strip, (0, ph + gap))

    d = ImageDraw.Draw(canvas)
    prx1, pry1, prx2, pry2 = ax1 * scale, ay1 * scale, ax2 * scale, ay2 * scale
    roi_lw = max(2, lw)
    dashed_rect(d, (prx1, pry1, prx2, pry2), WHITE, width=roi_lw + 1, dash=7)
    dashed_rect(d, (prx1, pry1, prx2, pry2), accent_color, width=roi_lw, dash=7)
    # Perspective dashed connector lines down to the bottom strip corners (COMPAG Fig. 10)
    dashed_line(d, (prx1, pry2), (1.0, float(ph + gap)), accent_color, width=max(1, roi_lw - 1), dash=7)
    dashed_line(d, (prx2, pry2), (float(pw - 2), float(ph + gap)), accent_color, width=max(1, roi_lw - 1), dash=7)
    d.rectangle((0, ph + gap, pw - 1, ph + gap + sh - 1), outline=accent_color, width=max(2, lw))
    return canvas


# --------------------------------------------------------------- bars & layout
def add_bars(img: Image.Image, title: str, legend: bool, font, show_bars: bool = True) -> Image.Image:
    """Add optional top title bar and bottom debug legend bar (classic debug style)."""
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


def add_academic_caption_below(img: Image.Image, caption: str, font, pad_top: int = 8, pad_bottom: int = 10) -> Image.Image:
    """Place a clean centered Times New Roman label directly beneath a panel (Fig. 15 style)."""
    if not caption:
        return img
    W, H = img.size
    fh = font_height(font)
    bar_h = fh + pad_top + pad_bottom
    canvas = Image.new("RGB", (W, H + bar_h), WHITE)
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)
    tb = d.textbbox((0, 0), caption, font=font)
    d.text(((W - (tb[2] - tb[0])) / 2.0, H + pad_top - tb[1]), caption, fill=DARK_TEXT, font=font)
    return canvas


def add_paper_legend_bar(
    img: Image.Image,
    *,
    det_color: str,
    callout_style: str,
    ours_callout_color: str,
    include_gt: bool,
    font,
) -> Image.Image:
    """Append a crisp centered publication legend strip at the bottom of a composed figure."""
    W, H = img.size
    fh = font_height(font)
    bar_h = fh + 22
    canvas = Image.new("RGB", (W, H + bar_h), WHITE)
    canvas.paste(img, (0, 0))
    d = ImageDraw.Draw(canvas)

    entries: list[tuple[str, tuple[int, int, int], bool, str]] = []
    if include_gt:
        entries.append(("Ground Truth", YELLOW, False, "rect"))
    det_col = det_color_for_class(0, det_color)
    entries.append(("Detection" if det_color != "by-class" else "Detection (by class)", det_col, False, "rect"))
    if callout_style == "typed":
        entries.append(("Missed (FN)", RED, True, "rect"))
        entries.append(("False Positive (FP)", ORANGE, True, "rect"))
        entries.append(("Misclassification", PURPLE, True, "rect"))
    elif callout_style == "circle":
        entries.append(("Difference Highlight", RED, False, "circle"))
    else:
        entries.append(("Difference Highlight", RED, False, "rect"))
    if ours_callout_color == "green":
        entries.append(("Improved (Ours)", GREEN, True, "rect"))

    swatch_w = max(20, int(round(fh * 1.35)))
    swatch_h = max(12, int(round(fh * 0.78)))
    item_gap = max(24, int(round(fh * 1.4)))
    txt_gap = 8

    widths = []
    for label, _, _, _ in entries:
        tb = d.textbbox((0, 0), label, font=font)
        widths.append(swatch_w + txt_gap + (tb[2] - tb[0]))
    total_w = sum(widths) + item_gap * max(0, len(entries) - 1)
    x = max(12.0, (W - total_w) * 0.5)
    cy = H + bar_h * 0.5

    for (label, col, is_dashed, shape), w_item in zip(entries, widths):
        sy1, sy2 = cy - swatch_h * 0.5, cy + swatch_h * 0.5
        if shape == "circle":
            d.ellipse((x, sy1, x + swatch_w, sy2), outline=col, width=2)
        elif is_dashed:
            dashed_rect(d, (x, sy1, x + swatch_w, sy2), col, width=2, dash=4)
        else:
            d.rectangle((x, sy1, x + swatch_w, sy2), outline=col, width=2)
        tb = d.textbbox((0, 0), label, font=font)
        d.text((x + swatch_w + txt_gap, cy - (tb[3] - tb[1]) * 0.5 - tb[1]), label, fill=DARK_TEXT, font=font)
        x += w_item + item_gap
    return canvas


def hstack(imgs: Sequence[Image.Image], gap: int = 10) -> Image.Image:
    h = max(i.size[1] for i in imgs)
    W = sum(i.size[0] for i in imgs) + gap * (len(imgs) - 1)
    out = Image.new("RGB", (W, h), WHITE)
    x = 0
    for i in imgs:
        out.paste(i, (x, 0))
        x += i.size[0] + gap
    return out


def pred_items(pred: np.ndarray, m: Match, gt: np.ndarray, keep_pred=None, keep_fn=None):
    """Build debug prediction + FN item list (TP=green, FP=blue, FN=red dashed)."""
    items = []
    for i, row in enumerate(pred):
        if keep_pred is not None and not keep_pred[i]:
            continue
        items.append((row, GREEN if m.pred_tp[i] else BLUE, False, True))
    for j, row in enumerate(gt):
        if not m.gt_hit[j] and (keep_fn is None or keep_fn[j]):
            items.append((row, RED, True, False))
    return items


def paper_det_items(pred: np.ndarray, det_color: str = "blue", keep_pred=None):
    """Build realistic paper detection item list (unmodified model predictions in clean color)."""
    items = []
    for i, row in enumerate(pred):
        if keep_pred is not None and not keep_pred[i]:
            continue
        items.append((row, det_color_for_class(int(row[0]), det_color), False, True))
    return items


# ------------------------------------------------ publication panel & multi-model sample
def render_single_paper_panel(
    base_orig: Image.Image,
    *,
    boxes_orig: np.ndarray,
    is_gt: bool,
    is_ours: bool,
    model_name: str,
    callouts: Sequence[CalloutBox],
    names: list[str] | None,
    max_side: int = 1280,
    det_color: str = "blue",
    callout_style: str = "red",
    callout_tag: str = "number",
    ours_callout_color: str = "red",
    show_label: bool = True,
    show_conf: bool = True,
    label_style: str = "outline",
    show_class_name: bool = True,
    zoom_mode: str = "none",
    roi_info: tuple[tuple[int, int, int, int], str] | None = None,
) -> Image.Image:
    """Render one publication-polished panel (real detections + synchronized difference callouts)."""
    orig_w, orig_h = base_orig.size
    s = min(1.0, max_side / max(orig_w, orig_h)) if max_side > 0 else 1.0
    base = base_orig.resize((round(orig_w * s), round(orig_h * s)), Image.Resampling.LANCZOS) if s < 1.0 else base_orig.copy()

    scaled = boxes_orig.copy()
    if len(scaled):
        scaled[:, 1:5] *= s

    lw = max(2, round(max(base.size) / 480))
    small_font = load_font(max(12, round(base.size[0] / 62)), serif=False, bold=True)
    badge_font = load_font(max(13, round(base.size[0] / 48)), serif=False, bold=True)

    if is_gt:
        items_s = [(r, YELLOW, False, False) for r in scaled]
        items_orig = [(r, YELLOW, False, False) for r in boxes_orig]
    else:
        items_s = paper_det_items(scaled, det_color=det_color)
        items_orig = paper_det_items(boxes_orig, det_color=det_color)

    panel = draw_boxes(
        base,
        items_s,
        names,
        lw,
        small_font,
        show_label=show_label,
        show_conf=show_conf and not is_gt,
        label_style=label_style,
        show_class_name=show_class_name,
    )
    panel = draw_callouts(
        panel,
        callouts,
        model_name=model_name,
        is_ours=is_ours,
        is_gt=is_gt,
        scale=s,
        callout_style=callout_style,
        callout_tag=callout_tag,
        ours_callout_color=ours_callout_color,
        lw=max(2, lw + 1),
        badge_font=badge_font,
    )

    if roi_info is not None and zoom_mode in ("inset", "strip"):
        roi_orig, corner = roi_info
        if zoom_mode == "inset":
            panel = apply_zoom_inset(
                panel,
                base_orig,
                s,
                items_orig,
                roi_orig,
                corner,
                names,
                lw,
                small_font,
                show_label=show_label,
                show_conf=show_conf and not is_gt,
                label_style=label_style,
                show_class_name=show_class_name,
                accent_color=YELLOW,
                callouts=callouts,
                model_name=model_name,
                is_ours=is_ours,
                is_gt=is_gt,
                callout_style=callout_style,
                callout_tag="none",
                ours_callout_color=ours_callout_color,
            )
        elif zoom_mode == "strip":
            panel = attach_zoom_strip_below(
                panel,
                base_orig,
                s,
                items_orig,
                roi_orig,
                names,
                lw,
                small_font,
                show_label=show_label,
                show_conf=show_conf and not is_gt,
                label_style=label_style,
                show_class_name=show_class_name,
                accent_color=YELLOW,
                callouts=callouts,
                model_name=model_name,
                is_ours=is_ours,
                is_gt=is_gt,
                callout_style=callout_style,
                callout_tag="none",
                ours_callout_color=ours_callout_color,
            )
    return panel


def render_multi_model_sample(
    row: dict,
    folder: Path,
    *,
    gt: np.ndarray,
    gt_active: np.ndarray,
    ours_spec: ModelSpec,
    baseline_specs: list[ModelSpec],
    preds_by_model: dict[str, np.ndarray],
    matches_by_model: dict[str, Match],
    stats_by_model: dict[str, SubsetStats],
    diffs_by_baseline: dict[str, DiffMasks],
    callouts: list[CalloutBox],
    names: list[str] | None,
    args,
    mode: str = "improvement",
) -> None:
    """Render paper-ready (and optional debug) comparison visuals and txt/stats for one sample."""
    p = Path(row["image"])
    base_orig = Image.open(p).convert("RGB")
    orig_w, orig_h = base_orig.size
    folder.mkdir(parents=True, exist_ok=True)

    # Determine zoom ROI shared across all columns
    zoom_mode = "strip" if args.zoom_strip else ("inset" if args.zoom_inset else "none")
    roi_info = None
    if zoom_mode != "none" and callouts:
        focus = np.array([[0, *c.box_xyxy, 1.0] for c in callouts], dtype=float)
        avoid_parts = [gt[gt_active]] + [preds_by_model[m.name] for m in [ours_spec, *baseline_specs] if len(preds_by_model[m.name])]
        avoid = np.vstack([a for a in avoid_parts if len(a)]) if any(len(a) for a in avoid_parts) else None
        roi_info = compute_zoom_roi(orig_w, orig_h, focus, avoid_boxes_orig=avoid)

    # Column order for paper figures: [GT (optional), Baseline1, Baseline2, ..., Ours]
    ordered_models = [*baseline_specs, ours_spec]
    include_gt = not getattr(args, "no_gt_panel", False)

    caption_font = load_font(max(18, round(min(orig_w, args.max_side or orig_w) / 34)), serif=True, bold=False)
    legend_font = load_font(max(15, round(min(orig_w, args.max_side or orig_w) / 42)), serif=True, bold=False)

    paper_panels: list[Image.Image] = []
    sub_idx = 0

    def _subfig_label(name: str, idx: int) -> str:
        letter = chr(ord("a") + (idx % 26))
        if getattr(args, "subfig_only", False):
            return f"({letter})"
        return f"({letter}) {name}"

    if include_gt:
        gt_panel = render_single_paper_panel(
            base_orig,
            boxes_orig=gt[gt_active],
            is_gt=True,
            is_ours=False,
            model_name="Ground Truth",
            callouts=callouts,
            names=names,
            max_side=args.max_side,
            det_color=args.det_color,
            callout_style=args.callout_style,
            callout_tag=args.callout_tag,
            ours_callout_color=args.ours_callout_color,
            show_label=not args.no_label,
            show_conf=False,
            label_style=args.label_style,
            show_class_name=not args.conf_only,
            zoom_mode=zoom_mode,
            roi_info=roi_info,
        )
        gt_panel.save(folder / "ground_truth.png")
        paper_panels.append(
            gt_panel if args.no_bars else add_academic_caption_below(gt_panel, _subfig_label("Ground Truth", sub_idx), caption_font)
        )
        sub_idx += 1

    for spec in ordered_models:
        st = stats_by_model[spec.name]
        active_pred = preds_by_model[spec.name][st.pred_mask]
        panel = render_single_paper_panel(
            base_orig,
            boxes_orig=active_pred,
            is_gt=False,
            is_ours=spec.is_ours,
            model_name=spec.name,
            callouts=callouts,
            names=names,
            max_side=args.max_side,
            det_color=args.det_color,
            callout_style=args.callout_style,
            callout_tag=args.callout_tag,
            ours_callout_color=args.ours_callout_color,
            show_label=not args.no_label,
            show_conf=not args.no_conf,
            label_style=args.label_style,
            show_class_name=not args.conf_only,
            zoom_mode=zoom_mode,
            roi_info=roi_info,
        )
        panel.save(folder / f"model_{spec.slug}.png")
        write_yolo_txt(folder / f"model_{spec.slug}.txt", active_pred, orig_w, orig_h, with_conf=True)
        paper_panels.append(
            panel if args.no_bars else add_academic_caption_below(panel, _subfig_label(spec.name, sub_idx), caption_font)
        )
        sub_idx += 1

    # Save paper-ready horizontal comparison strip
    paper_strip = hstack(paper_panels, gap=14)
    if not args.no_bars and not getattr(args, "no_legend", False):
        paper_strip = add_paper_legend_bar(
            paper_strip,
            det_color=args.det_color,
            callout_style=args.callout_style,
            ours_callout_color=args.ours_callout_color,
            include_gt=include_gt,
            font=legend_font,
        )
    paper_fname = "paper_comparison_regression.png" if mode == "regression" else "paper_comparison.png"
    paper_strip.save(folder / paper_fname, dpi=(args.dpi, args.dpi))

    # Also keep classic 2-model debug panels when `--style debug` or `--keep-debug` is active (or 2-model compat)
    if args.style == "debug" or getattr(args, "keep_debug", False):
        primary_base = baseline_specs[0]
        _render_debug_pair(
            base_orig=base_orig,
            folder=folder,
            gt=gt,
            b_pred=preds_by_model[ours_spec.name],
            w_pred=preds_by_model[primary_base.name],
            mb=matches_by_model[ours_spec.name],
            mw=matches_by_model[primary_base.name],
            sb=stats_by_model[ours_spec.name],
            sw=stats_by_model[primary_base.name],
            diff=diffs_by_baseline[primary_base.name],
            nb=ours_spec.name,
            nw=primary_base.name,
            names=names,
            args=args,
            mode=mode,
        )

    # Write detailed per-image stats across all models
    stat_lines = [
        f"image: {p}",
        f"size: {orig_w}x{orig_h}",
        f"n_gt: {row['n_gt']}",
        f"callouts: {len(callouts)} ({', '.join(f'#{c.index}:{c.kind}' for c in callouts) or 'none'})",
        "",
    ]
    for spec in [ours_spec, *baseline_specs]:
        st = stats_by_model[spec.name]
        role = "ours" if spec.is_ours else "baseline"
        stat_lines += [
            f"[{role}] {spec.name}",
            f"TP: {st.tp}  FP: {st.fp}  FN: {st.fn}  Miscls: {st.miscls}",
            f"precision: {st.p:.4f}  recall: {st.r:.4f}  f1: {st.f1:.4f}",
            "",
        ]
    stat_lines += [
        "[deltas vs baselines]",
        f"avg_delta_f1: {row['avg_d_f1']:+.4f}",
        f"primary_delta_f1: {row['d_f1']:+.4f}",
        f"n_baselines_beaten: {row['n_baselines_beaten']}/{len(baseline_specs)}",
        f"recovered_gt_sum: {row['total_fixed_fn']}",
        f"miscls_fixed_sum: {row['total_fixed_miscls']}",
        f"removed_fp_sum: {row['total_removed_fp']}",
    ]
    (folder / "stats.txt").write_text("\n".join(stat_lines) + "\n", encoding="utf-8")

    (folder / "source.txt").write_text(
        f"filename: {p.name}\n"
        f"path: {p}\n"
        f"size: {orig_w}x{orig_h}\n"
        f"n_gt: {row['n_gt']}\n"
        f"avg_delta_f1: {row['avg_d_f1']:+.4f}\n"
        f"delta_f1: {row['d_f1']:+.4f}\n"
        f"recovered_gt: {row['fixed_fn']}\n"
        f"fp_reduction: {row['d_fp']}\n",
        encoding="utf-8",
    )


def _render_debug_pair(
    *,
    base_orig: Image.Image,
    folder: Path,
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
    args,
    mode: str,
) -> None:
    """Render classic GT | Better | Worse TP(green)/FN(red)/FP(blue) diagnostic images."""
    orig_w, orig_h = base_orig.size
    s = min(1.0, args.max_side / max(orig_w, orig_h)) if args.max_side > 0 else 1.0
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

    gt_idx = np.where(sb.gt_mask)[0]
    gt_raw = draw_boxes(base.copy(), [(g_s[j], YELLOW, False, False) for j in gt_idx], names, lw, small,
                        show_label=not args.no_label, show_conf=False, label_style="pill")
    b_raw = draw_boxes(base.copy(), pred_items(b_s, mb, g_s, keep_pred=sb.pred_mask, keep_fn=sb.gt_mask), names, lw, small,
                       show_label=not args.no_label, show_conf=not args.no_conf, label_style="pill")
    w_raw = draw_boxes(base.copy(), pred_items(w_s, mw, g_s, keep_pred=sw.pred_mask, keep_fn=sw.gt_mask), names, lw, small,
                       show_label=not args.no_label, show_conf=not args.no_conf, label_style="pill")

    t_gt = f"Ground Truth ({sb.n_gt})"
    t_b = f"Better: {nb}  P={sb.p:.2f} R={sb.r:.2f} F1={sb.f1:.2f}"
    t_w = f"Worse: {nw}  P={sw.p:.2f} R={sw.r:.2f} F1={sw.f1:.2f}"
    show_bars = not args.no_bars

    add_bars(
        hstack([
            add_bars(gt_raw, t_gt, False, font, show_bars=show_bars),
            add_bars(b_raw, t_b, False, font, show_bars=show_bars),
            add_bars(w_raw, t_w, False, font, show_bars=show_bars),
        ], gap=6),
        "",
        True,
        font,
        show_bars=show_bars,
    ).save(folder / "side_by_side_debug.jpg", quality=92)

    keep_tp = (args.diff_mode == "keep-tp")
    if mode == "regression":
        b_tp_mask = diff.b_common_tp if keep_tp else np.zeros(len(b_pred), dtype=bool)
        w_tp_mask = (diff.w_common_tp | diff.w_new_miss_tp) if keep_tp else diff.w_new_miss_tp
        b_items = [(b_s[i], GREEN, False, True) for i in np.where(b_tp_mask)[0]]
        b_items += [(b_s[i], BLUE, False, True) for i in np.where(diff.new_fp)[0]]
        b_items += [(g_s[j], RED, True, False) for j in np.where(diff.new_miss_gt)[0]]
        w_items = [(w_s[i], GREEN, False, True) for i in np.where(w_tp_mask)[0]]
        fname = "side_by_side_regressions_debug.jpg"
    else:
        b_tp_mask = (diff.b_common_tp | diff.b_fixed_tp) if keep_tp else diff.b_fixed_tp
        w_tp_mask = diff.w_common_tp if keep_tp else np.zeros(len(w_pred), dtype=bool)
        b_items = [(b_s[i], GREEN, False, True) for i in np.where(b_tp_mask)[0]]
        w_items = [(w_s[i], GREEN, False, True) for i in np.where(w_tp_mask)[0]]
        w_items += [(w_s[i], BLUE, False, True) for i in np.where(diff.removed_fp)[0]]
        w_items += [(g_s[j], RED, True, False) for j in np.where(diff.fixed_gt)[0]]
        fname = "side_by_side_improvements_debug.jpg"

    b_imp = draw_boxes(base.copy(), b_items, names, lw, small, show_label=not args.no_label, show_conf=not args.no_conf, label_style="pill")
    w_imp = draw_boxes(base.copy(), w_items, names, lw, small, show_label=not args.no_label, show_conf=not args.no_conf, label_style="pill")
    add_bars(
        hstack([
            add_bars(gt_raw, t_gt, False, font, show_bars=show_bars),
            add_bars(b_imp, f"Better: {nb} (+{int(diff.fixed_gt.sum())} GT, -{int(diff.removed_fp.sum())} FP)", False, font, show_bars=show_bars),
            add_bars(w_imp, f"Worse: {nw}", False, font, show_bars=show_bars),
        ], gap=6),
        "",
        True,
        font,
        show_bars=show_bars,
    ).save(folder / fname, quality=92)
