"""Publication-grade multi-model figure grid composer (Vector PDF, 500 DPI PNG/TIFF, LaTeX).

Supports 3 templates extracted from top agricultural & CV SCI papers:
  1. model-rows      (e.g. AIIA 2026 Fig. 16/24/27): Rows = Models (left bold serif labels),
                     Columns = Scenes ((a), (b), (c) centered at bottom).
  2. scene-rows      (classic CVPR/COMPAG): Columns = Models ((a) GT, (b) Baseline, ..., Ours),
                     Rows = Scenes (left scene tags).
  3. ablation-strip  (e.g. COMPAG 2024 Fig. 10): Top row = full images with dashed ROI,
                     Bottom row = zero-occlusion zoomed crop strip with perspective dashed lines,
                     centered serif '(a) Model' captions below.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw

from .io_utils import ModelSpec
from .matching import CalloutBox, SubsetStats
from .viz import (
    BLACK,
    DARK_TEXT,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    WHITE,
    YELLOW,
    _connector_pairs,
    callout_color_for_kind,
    callout_short_text,
    compute_zoom_roi,
    det_color_for_class,
    render_single_paper_panel,
)


def _rgb01(rgb: tuple[int, int, int]) -> tuple[float, float, float]:
    return (rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)


def _center_crop_to_aspect(img: Image.Image, boxes: np.ndarray, callouts: list[CalloutBox], target_ar: float):
    """Non-destructively letterbox/pad to target aspect ratio (preserves all boxes cleanly)."""
    w, h = img.size
    cur_ar = w / max(1, h)
    if abs(cur_ar - target_ar) < 0.03:
        return img, boxes, callouts, (0, 0)
    if cur_ar < target_ar:
        new_w = int(round(h * target_ar))
        ox, oy = (new_w - w) // 2, 0
        canvas = Image.new("RGB", (new_w, h), WHITE)
    else:
        new_h = int(round(w / target_ar))
        ox, oy = 0, (new_h - h) // 2
        canvas = Image.new("RGB", (w, new_h), WHITE)
    canvas.paste(img, (ox, oy))

    shifted_boxes = boxes.copy()
    if len(shifted_boxes):
        shifted_boxes[:, [1, 3]] += ox
        shifted_boxes[:, [2, 4]] += oy

    shifted_callouts = [
        CalloutBox(
            index=c.index,
            box_xyxy=(c.box_xyxy[0] + ox, c.box_xyxy[1] + oy, c.box_xyxy[2] + ox, c.box_xyxy[3] + oy),
            kind=c.kind,
            affected_models=c.affected_models,
            priority=c.priority,
            gt_idx=c.gt_idx,
        )
        for c in callouts
    ]
    return canvas, shifted_boxes, shifted_callouts, (ox, oy)


def _draw_vector_panel_matplotlib(
    ax,
    img_rgb: np.ndarray,
    *,
    boxes: np.ndarray,
    is_gt: bool,
    is_ours: bool,
    model_name: str,
    callouts: Sequence[CalloutBox],
    names: list[str] | None,
    args,
    roi_orig: tuple[int, int, int, int] | None = None,
    corner: str = "br",
    zoom_inset: bool = False,
    view_window: tuple[float, float, float, float] | None = None,
) -> None:
    """Render an image with crisp TRUE VECTOR bounding boxes, labels, callouts, and optional inset."""
    import matplotlib.patches as patches
    import matplotlib.patheffects as pe

    H, W = img_rgb.shape[:2]
    ax.imshow(img_rgb)
    if view_window is not None:
        vx1, vy1, vx2, vy2 = view_window
        ax.set_xlim(vx1, vx2)
        ax.set_ylim(vy2, vy1)
    else:
        vx1, vy1, vx2, vy2 = 0.0, 0.0, float(W), float(H)
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)

    vw, vh = max(1.0, vx2 - vx1), max(1.0, vy2 - vy1)
    lw_det = 0.95 if view_window is not None else 0.85
    lw_call = 1.55 if view_window is not None else 1.45
    show_label = not args.no_label and args.label_style != "none"
    show_conf = (not args.no_conf) and (not is_gt)
    show_cls = not getattr(args, "conf_only", False)

    # Layer 1: real detection boxes (or GT boxes)
    for row in boxes:
        c_id, x1, y1, x2, y2, conf = row
        if x2 <= vx1 or x1 >= vx2 or y2 <= vy1 or y1 >= vy2:
            continue
        bw, bh = max(0.5, x2 - x1), max(0.5, y2 - y1)
        col = _rgb01(YELLOW if is_gt else det_color_for_class(int(c_id), args.det_color))
        rect = patches.Rectangle((x1, y1), bw, bh, linewidth=lw_det, edgecolor=col, facecolor="none", zorder=3)
        ax.add_patch(rect)

        if show_label:
            parts = []
            if show_cls:
                parts.append(names[int(c_id)] if names and 0 <= int(c_id) < len(names) else str(int(c_id)))
            if show_conf:
                parts.append(f"{conf:.2f}")
            txt = " ".join(parts).strip()
            if txt:
                ty = max(vy1 + 2.0, y1 - 2.0)
                va = "bottom" if (y1 - vy1) > vh * 0.07 else "top"
                if va == "top":
                    ty = y1 + 2.0
                if args.label_style == "outline":
                    ax.text(
                        max(vx1 + 2.0, x1 + 1.0),
                        ty,
                        txt,
                        color="white",
                        fontsize=5.4 if view_window is not None else 5.0,
                        fontweight="bold",
                        va=va,
                        ha="left",
                        clip_on=True,
                        zorder=5,
                        path_effects=[pe.withStroke(linewidth=1.4, foreground="black")],
                    )
                else:
                    ax.text(
                        max(vx1 + 2.0, x1),
                        ty,
                        txt,
                        color="black" if is_gt else "white",
                        fontsize=5.0,
                        fontweight="bold",
                        va=va,
                        ha="left",
                        clip_on=True,
                        zorder=5,
                        bbox=dict(boxstyle="square,pad=0.12", facecolor=col, edgecolor="none", alpha=0.88),
                    )

    # Layer 2: synchronized difference highlight callouts
    pad = max(3.0, min(vw, vh) * 0.012)
    placed_arrows: list[tuple[float, float]] = []
    for c in callouts:
        is_error_here = model_name in c.affected_models
        if not is_error_here and not is_ours and not is_gt:
            continue
        if c.box_xyxy[2] <= vx1 or c.box_xyxy[0] >= vx2 or c.box_xyxy[3] <= vy1 or c.box_xyxy[1] >= vy2:
            continue
        x1 = max(vx1 + 2.0, c.box_xyxy[0] - pad)
        y1 = max(vy1 + 2.0, c.box_xyxy[1] - pad)
        x2 = min(vx2 - 2.0, c.box_xyxy[2] + pad)
        y2 = min(vy2 - 2.0, c.box_xyxy[3] + pad)
        bw, bh = max(2.0, x2 - x1), max(2.0, y2 - y1)

        base_col = callout_color_for_kind(c.kind, callout_style=args.callout_style)
        col = _rgb01(GREEN if (is_ours and not is_error_here and args.ours_callout_color == "green") else base_col)
        ls = "--" if ((not is_error_here) or (args.callout_style == "typed")) else "-"

        if args.callout_style == "circle":
            ep = max(4.0, min(bw, bh) * 0.25)
            ell_halo = patches.Ellipse(
                ((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                bw + 2 * ep,
                bh + 2 * ep,
                linewidth=lw_call + 0.9,
                edgecolor="white",
                facecolor="none",
                zorder=6,
            )
            ell = patches.Ellipse(
                ((x1 + x2) * 0.5, (y1 + y2) * 0.5),
                bw + 2 * ep,
                bh + 2 * ep,
                linewidth=lw_call,
                linestyle=ls,
                edgecolor=col,
                facecolor="none",
                zorder=7,
            )
            ax.add_patch(ell_halo)
            ax.add_patch(ell)
        else:
            r_rad = max(2.0, min(vw, vh) * 0.008)
            r_halo = patches.FancyBboxPatch(
                (x1, y1),
                bw,
                bh,
                boxstyle=f"round,pad=0,rounding_size={r_rad}",
                linewidth=lw_call + 0.9,
                linestyle=ls,
                edgecolor="white",
                facecolor="none",
                zorder=6,
            )
            r_main = patches.FancyBboxPatch(
                (x1, y1),
                bw,
                bh,
                boxstyle=f"round,pad=0,rounding_size={r_rad}",
                linewidth=lw_call,
                linestyle=ls,
                edgecolor=col,
                facecolor="none",
                zorder=7,
            )
            ax.add_patch(r_halo)
            ax.add_patch(r_main)

        if args.callout_tag == "number":
            ax.text(
                x1,
                max(vy1 + 6.0, y1 - 3.0),
                str(c.index),
                color="white",
                fontsize=5.5,
                fontweight="bold",
                ha="center",
                va="center",
                clip_on=True,
                zorder=9,
                bbox=dict(boxstyle="circle,pad=0.18", facecolor=col, edgecolor="white", linewidth=0.7),
            )
        elif args.callout_tag == "arrow" and is_error_here:
            cx_b = (x1 + x2) * 0.5
            above = (y1 - vy1) > vh * 0.16
            # Stagger label below if a previous arrow label sits nearby above
            if any(abs(cx_b - px) < vw * 0.14 and abs((y1 - vh * 0.09) - py) < vh * 0.10 for px, py in placed_arrows):
                above = not above
            ty = max(vy1 + 8.0, y1 - vh * 0.095) if above else min(vy2 - 8.0, y2 + vh * 0.095)
            tx = max(vx1 + vw * 0.08, min(vx2 - vw * 0.08, cx_b))
            placed_arrows.append((tx, ty))
            ax.annotate(
                callout_short_text(c.kind),
                xy=(cx_b, y1 if above else y2),
                xytext=(tx, ty),
                color=col,
                fontsize=5.6,
                fontweight="bold",
                ha="center",
                va="center",
                clip_on=True,
                zorder=9,
                path_effects=[pe.withStroke(linewidth=1.5, foreground="white")],
                arrowprops=dict(arrowstyle="->", color=col, lw=1.1, shrinkA=1, shrinkB=2),
            )

    # Optional vector inset (AIIA Fig. 16 / 24 style) with crisp non-crossing dashed connector lines
    if zoom_inset and roi_orig is not None:
        rx1, ry1, rx2, ry2 = roi_orig
        roi_w, roi_h = max(1, rx2 - rx1), max(1, ry2 - ry1)
        accent = _rgb01(YELLOW)
        ax.add_patch(
            patches.Rectangle((rx1, ry1), roi_w, roi_h, linewidth=1.6, linestyle="--", edgecolor="white", facecolor="none", zorder=8)
        )
        ax.add_patch(
            patches.Rectangle((rx1, ry1), roi_w, roi_h, linewidth=1.0, linestyle="--", edgecolor=accent, facecolor="none", zorder=9)
        )

        iw_frac = 0.36
        ih_frac = iw_frac * (roi_h / max(1, roi_w)) * (W / max(1, H))
        if ih_frac > 0.36:
            ih_frac = 0.36
            iw_frac = ih_frac * (roi_w / max(1, roi_h)) * (H / max(1, W))
        m = 0.02
        if corner == "tl":
            bounds = [m, 1.0 - m - ih_frac, iw_frac, ih_frac]
            ix1_d, iy1_d = m * W, m * H
        elif corner == "tr":
            bounds = [1.0 - m - iw_frac, 1.0 - m - ih_frac, iw_frac, ih_frac]
            ix1_d, iy1_d = (1.0 - m - iw_frac) * W, m * H
        elif corner == "bl":
            bounds = [m, m, iw_frac, ih_frac]
            ix1_d, iy1_d = m * W, (1.0 - m - ih_frac) * H
        else:
            bounds = [1.0 - m - iw_frac, m, iw_frac, ih_frac]
            ix1_d, iy1_d = (1.0 - m - iw_frac) * W, (1.0 - m - ih_frac) * H
        ix2_d, iy2_d = ix1_d + iw_frac * W, iy1_d + ih_frac * H

        # Non-crossing dashed yellow perspective connector lines between ROI and inset
        for p0, p1 in _connector_pairs((float(rx1), float(ry1), float(rx2), float(ry2)), (ix1_d, iy1_d, ix2_d, iy2_d)):
            ax.plot([p0[0], p1[0]], [p0[1], p1[1]], linestyle="--", color=accent, linewidth=0.95, zorder=9)

        axins = ax.inset_axes(bounds, zorder=10)
        axins.imshow(img_rgb)
        axins.set_xlim(rx1, rx2)
        axins.set_ylim(ry2, ry1)
        axins.set_xticks([])
        axins.set_yticks([])
        for sp in axins.spines.values():
            sp.set_edgecolor(accent)
            sp.set_linestyle("--")
            sp.set_linewidth(1.15)

        for row in boxes:
            c_id, x1, y1, x2, y2, conf = row
            if x2 <= rx1 or x1 >= rx2 or y2 <= ry1 or y1 >= ry2:
                continue
            col = _rgb01(YELLOW if is_gt else det_color_for_class(int(c_id), args.det_color))
            axins.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, linewidth=1.0, edgecolor=col, facecolor="none"))

        for c in callouts:
            is_error_here = model_name in c.affected_models
            if not is_error_here and not is_ours and not is_gt:
                continue
            cx1, cy1, cx2, cy2 = c.box_xyxy
            if cx2 <= rx1 or cx1 >= rx2 or cy2 <= ry1 or cy1 >= ry2:
                continue
            base_col = callout_color_for_kind(c.kind, callout_style=args.callout_style)
            col = _rgb01(GREEN if (is_ours and not is_error_here and args.ours_callout_color == "green") else base_col)
            ls = "--" if ((not is_error_here) or (args.callout_style == "typed")) else "-"
            axins.add_patch(
                patches.Rectangle((cx1 - 3, cy1 - 3), (cx2 - cx1) + 6, (cy2 - cy1) + 6, linewidth=1.3, linestyle=ls, edgecolor=col, facecolor="none")
            )


def _add_matplotlib_legend(fig, *, det_color: str, callout_style: str, ours_callout_color: str, include_gt: bool) -> None:
    import matplotlib.patches as patches

    handles = []
    if include_gt:
        handles.append(patches.Patch(facecolor="none", edgecolor=_rgb01(YELLOW), linewidth=1.3, label="Ground Truth"))
    det_col = _rgb01(det_color_for_class(0, det_color))
    handles.append(
        patches.Patch(
            facecolor="none",
            edgecolor=det_col,
            linewidth=1.3,
            label="Detection" if det_color != "by-class" else "Detection (by class)",
        )
    )
    if callout_style == "typed":
        handles.append(patches.Patch(facecolor="none", edgecolor=_rgb01(RED), linestyle="--", linewidth=1.5, label="Missed detection (FN)"))
        handles.append(patches.Patch(facecolor="none", edgecolor=_rgb01(ORANGE), linestyle="--", linewidth=1.5, label="False positive (FP)"))
        handles.append(patches.Patch(facecolor="none", edgecolor=_rgb01(PURPLE), linestyle="--", linewidth=1.5, label="Misclassification"))
    else:
        handles.append(patches.Patch(facecolor="none", edgecolor=_rgb01(RED), linewidth=1.5, label="Difference highlight"))
    if ours_callout_color == "green":
        handles.append(patches.Patch(facecolor="none", edgecolor=_rgb01(GREEN), linestyle="--", linewidth=1.5, label="Improved (Ours)"))

    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=len(handles),
        frameon=False,
        fontsize=8.5,
        bbox_to_anchor=(0.5, 0.005),
        handlelength=1.8,
        columnspacing=1.5,
    )


def _save_figure_multi_format(fig, stem_path: Path, formats: list[str], dpi: int) -> list[Path]:
    saved: list[Path] = []
    for fmt in formats:
        f = fmt.lower().lstrip(".")
        target = stem_path.with_suffix(f".{f}")
        if f == "pdf":
            fig.savefig(target, format="pdf", bbox_inches="tight", pad_inches=0.06)
        elif f in ("tif", "tiff"):
            # Render high-DPI PNG in memory or save via Pillow with LZW compression for Elsevier
            tmp_png = stem_path.with_suffix("._tmp.png")
            fig.savefig(tmp_png, format="png", dpi=dpi, bbox_inches="tight", pad_inches=0.06)
            with Image.open(tmp_png) as im:
                im.convert("RGB").save(target, compression="tiff_lzw", dpi=(dpi, dpi))
            tmp_png.unlink(missing_ok=True)
        else:
            fig.savefig(target, format=f, dpi=dpi, bbox_inches="tight", pad_inches=0.06)
        saved.append(target)
    return saved


def _compose_grid_matplotlib(
    *,
    paper_dir: Path,
    scenes: list[tuple[str, dict]],
    ordered_specs: list[ModelSpec],
    include_gt: bool,
    scene_data: dict[Path, dict],
    names: list[str] | None,
    args,
    formats: list[str],
) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif", "Times"]
    plt.rcParams["pdf.fonttype"] = 42  # Embed TrueType fonts cleanly (Elsevier/IEEE requirement)
    plt.rcParams["ps.fonttype"] = 42

    # Build ordered model entries: optionally prepend Ground Truth
    model_entries: list[tuple[str, bool, bool]] = []  # (name, is_gt, is_ours)
    if include_gt:
        model_entries.append(("Ground Truth", True, False))
    for spec in ordered_specs:
        model_entries.append((spec.name, False, spec.is_ours))

    # Determine common aspect ratio (median of chosen scenes)
    ars = []
    for _, row in scenes:
        with Image.open(row["image"]) as im:
            ars.append(im.size[0] / max(1, im.size[1]))
    target_ar = float(np.median(ars)) if ars else 4.0 / 3.0
    target_ar = max(0.85, min(2.0, target_ar))

    n_scenes = len(scenes)
    n_models = len(model_entries)
    template = args.template

    if template == "model-rows":
        n_rows, n_cols = n_models, n_scenes
    else:
        n_rows, n_cols = n_scenes, n_models

    # Size figure for standard double-column SCI width (~7.16 inches = 182 mm)
    fig_w = max(7.16, min(11.0, n_cols * 2.15))
    cell_w = fig_w / max(1, n_cols)
    cell_h = cell_w / target_ar
    extra_h = 0.65 if not getattr(args, "no_legend", False) else 0.35
    fig_h = n_rows * cell_h + extra_h

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(fig_w, fig_h), squeeze=False)
    fig.patch.set_facecolor("white")

    # Pre-load each scene once (padded to uniform aspect ratio + shared ROI)
    prepared_scenes: list[dict] = []
    for scene_tag, row in scenes:
        p = Path(row["image"])
        sd = scene_data[p]
        base_orig = Image.open(p).convert("RGB")
        gt_active = sd["gt"][sd["gt_active"]]
        padded_img, padded_gt, padded_callouts, (ox, oy) = _center_crop_to_aspect(
            base_orig, gt_active, sd["callouts"], target_ar
        )
        img_np = np.asarray(padded_img)
        pw, ph = padded_img.size

        padded_preds: dict[str, np.ndarray] = {}
        for spec in ordered_specs:
            st: SubsetStats = sd["stats"][spec.name]
            arr = sd["preds"][spec.name][st.pred_mask].copy()
            if len(arr):
                arr[:, [1, 3]] += ox
                arr[:, [2, 4]] += oy
            padded_preds[spec.name] = arr

        roi_orig, corner = None, "br"
        if args.zoom_inset and padded_callouts:
            focus = np.array([[0, *c.box_xyxy, 1.0] for c in padded_callouts], dtype=float)
            avoid_parts = [padded_gt] + [a for a in padded_preds.values() if len(a)]
            avoid = np.vstack([a for a in avoid_parts if len(a)]) if any(len(a) for a in avoid_parts) else None
            rinfo = compute_zoom_roi(pw, ph, focus, avoid_boxes_orig=avoid)
            if rinfo is not None:
                roi_orig, corner = rinfo

        prepared_scenes.append(
            dict(
                tag=scene_tag,
                row=row,
                img_np=img_np,
                gt=padded_gt,
                preds=padded_preds,
                callouts=padded_callouts,
                roi_orig=roi_orig,
                corner=corner,
            )
        )

    for r_i in range(n_rows):
        for c_i in range(n_cols):
            ax = axes[r_i, c_i]
            if template == "model-rows":
                m_name, is_gt, is_ours = model_entries[r_i]
                sc = prepared_scenes[c_i]
            else:
                sc = prepared_scenes[r_i]
                m_name, is_gt, is_ours = model_entries[c_i]

            boxes = sc["gt"] if is_gt else sc["preds"][m_name]
            _draw_vector_panel_matplotlib(
                ax,
                sc["img_np"],
                boxes=boxes,
                is_gt=is_gt,
                is_ours=is_ours,
                model_name=m_name,
                callouts=sc["callouts"],
                names=names,
                args=args,
                roi_orig=sc["roi_orig"],
                corner=sc["corner"],
                zoom_inset=args.zoom_inset,
            )

            # Academic labels matching AIIA Fig. 16 / 24 and COMPAG Fig. 8 / 15
            if template == "model-rows":
                if c_i == 0:
                    ax.set_ylabel(
                        m_name,
                        fontsize=9.5,
                        fontweight="bold",
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=10,
                    )
                if r_i == n_rows - 1:
                    letter = chr(ord("a") + (c_i % 26))
                    lbl = f"({letter})" if getattr(args, "subfig_only", False) else f"({letter}) {sc['tag']}"
                    ax.set_xlabel(lbl, fontsize=9.5, fontweight="bold", labelpad=5)
            else:
                if c_i == 0 and n_scenes > 1:
                    ax.set_ylabel(
                        sc["tag"],
                        fontsize=9.0,
                        fontweight="bold",
                        rotation=90,
                        ha="center",
                        va="center",
                        labelpad=8,
                    )
                if r_i == n_rows - 1:
                    letter = chr(ord("a") + (c_i % 26))
                    lbl = f"({letter})" if getattr(args, "subfig_only", False) else f"({letter}) {m_name}"
                    ax.set_xlabel(lbl, fontsize=9.5, fontweight="bold" if is_ours else "normal", labelpad=5)

    bottom_margin = 0.08 if not getattr(args, "no_legend", False) else 0.04
    plt.subplots_adjust(left=0.14 if template == "model-rows" else 0.05, right=0.99, top=0.98, bottom=bottom_margin, wspace=0.04, hspace=0.06)

    if not getattr(args, "no_legend", False):
        _add_matplotlib_legend(
            fig,
            det_color=args.det_color,
            callout_style=args.callout_style,
            ours_callout_color=args.ours_callout_color,
            include_gt=include_gt,
        )

    saved = _save_figure_multi_format(fig, paper_dir / "qualitative_comparison", formats, args.dpi)
    plt.close(fig)
    return saved


def _compose_ablation_strip_matplotlib(
    *,
    paper_dir: Path,
    scene_tag: str,
    row: dict,
    ordered_specs: list[ModelSpec],
    include_gt: bool,
    sd: dict,
    names: list[str] | None,
    args,
    formats: list[str],
) -> list[Path]:
    """Compose COMPAG 2024 Fig. 10 style: Top = full images + ROI, Bottom = zoomed strip + dashed lines."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt
    from matplotlib.patches import ConnectionPatch

    plt.rcParams["font.family"] = "serif"
    plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif", "Times"]
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42

    p = Path(row["image"])
    base_orig = Image.open(p).convert("RGB")
    orig_w, orig_h = base_orig.size
    img_np = np.asarray(base_orig)
    callouts: list[CalloutBox] = sd["callouts"]

    # Pick densest callout ROI for bottom strip
    focus = (
        np.array([[0, *c.box_xyxy, 1.0] for c in callouts], dtype=float)
        if callouts
        else sd["gt"][sd["gt_active"]]
    )
    rinfo = compute_zoom_roi(orig_w, orig_h, focus) if len(focus) else None
    if rinfo is None:
        rx1, ry1, rx2, ry2 = int(orig_w * 0.25), int(orig_h * 0.25), int(orig_w * 0.75), int(orig_h * 0.75)
    else:
        rx1, ry1, rx2, ry2 = rinfo[0]

    # Match ROI aspect ratio to ~1.8:1 for a sleek wide bottom strip
    strip_ar = max(1.4, min(2.2, (orig_w / max(1, orig_h)) * 1.45))
    cx, cy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
    rw, rh = float(rx2 - rx1), float(ry2 - ry1)
    if rw / max(1.0, rh) < strip_ar:
        rw = min(float(orig_w), rh * strip_ar)
    else:
        rh = min(float(orig_h), rw / strip_ar)
    ax1 = int(round(max(0.0, min(orig_w - rw, cx - rw * 0.5))))
    ay1 = int(round(max(0.0, min(orig_h - rh, cy - rh * 0.5))))
    ax2 = int(round(min(float(orig_w), ax1 + rw)))
    ay2 = int(round(min(float(orig_h), ay1 + rh)))

    model_entries: list[tuple[str, bool, bool]] = []
    if include_gt:
        model_entries.append(("Ground Truth", True, False))
    for spec in ordered_specs:
        model_entries.append((spec.name, False, spec.is_ours))

    n_cols = len(model_entries)
    fig_w = max(7.16, min(11.0, n_cols * 2.15))
    col_w = fig_w / max(1, n_cols)
    top_h = col_w / (orig_w / max(1, orig_h))
    bot_h = col_w / strip_ar
    fig_h = top_h + bot_h + (0.75 if not getattr(args, "no_legend", False) else 0.45)

    fig, axes = plt.subplots(
        2,
        n_cols,
        figsize=(fig_w, fig_h),
        gridspec_kw={"height_ratios": [top_h, bot_h]},
        squeeze=False,
    )
    fig.patch.set_facecolor("white")
    accent = _rgb01(YELLOW)

    for c_i, (m_name, is_gt, is_ours) in enumerate(model_entries):
        boxes = sd["gt"][sd["gt_active"]] if is_gt else sd["preds"][m_name][sd["stats"][m_name].pred_mask]
        ax_top = axes[0, c_i]
        ax_bot = axes[1, c_i]

        _draw_vector_panel_matplotlib(
            ax_top,
            img_np,
            boxes=boxes,
            is_gt=is_gt,
            is_ours=is_ours,
            model_name=m_name,
            callouts=callouts,
            names=names,
            args=args,
            zoom_inset=False,
        )
        # Dashed ROI rectangle on top panel
        ax_top.add_patch(patches.Rectangle((ax1, ay1), ax2 - ax1, ay2 - ay1, linewidth=1.6, linestyle="--", edgecolor="white", facecolor="none", zorder=9))
        ax_top.add_patch(patches.Rectangle((ax1, ay1), ax2 - ax1, ay2 - ay1, linewidth=1.1, linestyle="--", edgecolor=accent, facecolor="none", zorder=10))

        # Bottom zoomed strip (strictly clipped to view_window so no text escapes!)
        _draw_vector_panel_matplotlib(
            ax_bot,
            img_np,
            boxes=boxes,
            is_gt=is_gt,
            is_ours=is_ours,
            model_name=m_name,
            callouts=callouts,
            names=names,
            args=args,
            zoom_inset=False,
            view_window=(float(ax1), float(ay1), float(ax2), float(ay2)),
        )
        for sp in ax_bot.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(accent)
            sp.set_linewidth(1.1)

        # Perspective dashed connector lines linking top ROI to bottom strip corners (COMPAG Fig. 10)
        for (px, py), (bx, by) in [((ax1, ay2), (ax1, ay1)), ((ax2, ay2), (ax2, ay1))]:
            con = ConnectionPatch(
                xyA=(px, py),
                coordsA=ax_top.transData,
                xyB=(bx, by),
                coordsB=ax_bot.transData,
                color=accent,
                linestyle="--",
                linewidth=1.0,
                zorder=11,
            )
            fig.add_artist(con)

        letter = chr(ord("a") + (c_i % 26))
        lbl = f"({letter})" if getattr(args, "subfig_only", False) else f"({letter}) {m_name}"
        ax_bot.set_xlabel(lbl, fontsize=9.5, fontweight="bold" if is_ours else "normal", labelpad=5)

    bottom_margin = 0.16 if not getattr(args, "no_legend", False) else 0.08
    plt.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=bottom_margin, wspace=0.04, hspace=0.06)

    if not getattr(args, "no_legend", False):
        _add_matplotlib_legend(
            fig,
            det_color=args.det_color,
            callout_style=args.callout_style,
            ours_callout_color=args.ours_callout_color,
            include_gt=include_gt,
        )

    saved = _save_figure_multi_format(fig, paper_dir / "ablation_zoom_strip", formats, args.dpi)
    plt.close(fig)
    return saved


def _write_latex_snippet(
    path: Path,
    *,
    ordered_specs: list[ModelSpec],
    include_gt: bool,
    scenes: list[tuple[str, dict]],
    args,
) -> None:
    model_names = (["Ground Truth"] if include_gt else []) + [s.name for s in ordered_specs]
    if args.callout_style == "typed":
        callout_desc = (
            "Red dashed boxes highlight missed detections (FN), orange dashed boxes indicate false positives (FP), "
            "and purple dashed boxes denote misclassifications."
        )
        callout_desc_zh = "红色虚线框标示漏检目标（FN），橙色虚线框标示误检目标（FP），紫色虚线框标示错检目标。"
    elif args.callout_style == "circle":
        callout_desc = "Red ellipses highlight key detection differences between baseline models and the proposed method."
        callout_desc_zh = "红色椭圆标出基线模型与本文方法之间的关键检测差异区域。"
    else:
        callout_desc = "Red highlight boxes indicate key detection differences (missed detections, false positives, or misclassifications) where the proposed method outperforms baselines."
        callout_desc_zh = "红色高亮框标示本文方法优于对比基线的关键差异区域（漏检修复、误检消除或错检纠正）。"

    det_desc = "Blue bounding boxes" if args.det_color == "blue" else (
        "Green bounding boxes" if args.det_color == "green" else "Colored bounding boxes"
    )
    scene_list = ", ".join(f"({chr(ord('a') + i)}) {tag}" for i, (tag, _) in enumerate(scenes))
    model_list = ", ".join(model_names)

    tex = (
        "% Auto-generated LaTeX figure template (Elsevier / IEEE double-column ready)\n"
        "% Compile with \\usepackage{graphicx}\n"
        "\\begin{figure*}[t]\n"
        "  \\centering\n"
        "  \\includegraphics[width=\\textwidth]{qualitative_comparison.pdf}\n"
        f"  \\caption{{Qualitative detection comparison among {model_list} across representative test scenes: {scene_list}. "
        f"{det_desc} denote model predictions. {callout_desc} "
        "(For interpretation of the references to color in this figure legend, the reader is referred to the web version of this article.)}\n"
        "  \\label{fig:qualitative_comparison}\n"
        "\\end{figure*}\n\n"
        "% --- 中文论文图注参考 ---\n"
        f"% 图 X 不同模型（{model_list}）在典型测试场景（{scene_list}）下的定性检测对比结果。{callout_desc_zh}\n"
    )
    path.write_text(tex, encoding="utf-8")


def compose_paper_figures(
    out_root: Path,
    *,
    scenes: list[tuple[str, dict]],
    ours_spec: ModelSpec,
    baseline_specs: list[ModelSpec],
    scene_data: dict[Path, dict],
    names: list[str] | None,
    args,
) -> dict[str, list[Path]]:
    """Generate publication-ready multi-model grids, zoom strip, individual panels, and LaTeX snippet."""
    if not scenes:
        return {}

    paper_dir = out_root / "paper_figures"
    panels_dir = paper_dir / "panels"
    paper_dir.mkdir(parents=True, exist_ok=True)
    panels_dir.mkdir(parents=True, exist_ok=True)

    ordered_specs = [*baseline_specs, ours_spec]
    include_gt = not getattr(args, "no_gt_panel", False)
    formats = [f.strip().lower() for f in args.export_formats.split(",") if f.strip()]

    results: dict[str, list[Path]] = {"grid": [], "ablation_strip": [], "panels": [], "latex": []}

    # 1. Export individual high-res polished panels for Word / Visio / PPT tweaking
    for idx, (scene_tag, row) in enumerate(scenes, 1):
        p = Path(row["image"])
        sd = scene_data[p]
        base_orig = Image.open(p).convert("RGB")
        sc_dir = panels_dir / f"{idx:02d}_{p.stem}"
        sc_dir.mkdir(parents=True, exist_ok=True)

        zoom_mode = "strip" if args.zoom_strip else ("inset" if args.zoom_inset else "none")
        roi_info = None
        if zoom_mode != "none" and sd["callouts"]:
            focus = np.array([[0, *c.box_xyxy, 1.0] for c in sd["callouts"]], dtype=float)
            roi_info = compute_zoom_roi(*base_orig.size, focus)

        if include_gt:
            im_gt = render_single_paper_panel(
                base_orig,
                boxes_orig=sd["gt"][sd["gt_active"]],
                is_gt=True,
                is_ours=False,
                model_name="Ground Truth",
                callouts=sd["callouts"],
                names=names,
                max_side=0,
                det_color=args.det_color,
                callout_style=args.callout_style,
                callout_tag=args.callout_tag,
                ours_callout_color=args.ours_callout_color,
                show_label=not args.no_label,
                show_conf=False,
                label_style=args.label_style,
                show_class_name=not getattr(args, "conf_only", False),
                zoom_mode=zoom_mode,
                roi_info=roi_info,
            )
            gt_path = sc_dir / "00_ground_truth.png"
            im_gt.save(gt_path, dpi=(args.dpi, args.dpi))
            results["panels"].append(gt_path)

        for m_i, spec in enumerate(ordered_specs, 1):
            active_pred = sd["preds"][spec.name][sd["stats"][spec.name].pred_mask]
            im_m = render_single_paper_panel(
                base_orig,
                boxes_orig=active_pred,
                is_gt=False,
                is_ours=spec.is_ours,
                model_name=spec.name,
                callouts=sd["callouts"],
                names=names,
                max_side=0,
                det_color=args.det_color,
                callout_style=args.callout_style,
                callout_tag=args.callout_tag,
                ours_callout_color=args.ours_callout_color,
                show_label=not args.no_label,
                show_conf=not args.no_conf,
                label_style=args.label_style,
                show_class_name=not getattr(args, "conf_only", False),
                zoom_mode=zoom_mode,
                roi_info=roi_info,
            )
            m_path = sc_dir / f"{m_i:02d}_{spec.slug}.png"
            im_m.save(m_path, dpi=(args.dpi, args.dpi))
            results["panels"].append(m_path)

    # 2. Compose multi-scene grid & COMPAG Fig. 10 ablation zoom strip via Matplotlib (true vector PDF!)
    try:
        import matplotlib  # noqa: F401
        has_mpl = True
    except ImportError:
        has_mpl = False

    if has_mpl:
        if args.template == "ablation-strip":
            tag0, row0 = scenes[0]
            results["ablation_strip"] = _compose_ablation_strip_matplotlib(
                paper_dir=paper_dir,
                scene_tag=tag0,
                row=row0,
                ordered_specs=ordered_specs,
                include_gt=include_gt,
                sd=scene_data[Path(row0["image"])],
                names=names,
                args=args,
                formats=formats,
            )
        else:
            results["grid"] = _compose_grid_matplotlib(
                paper_dir=paper_dir,
                scenes=scenes,
                ordered_specs=ordered_specs,
                include_gt=include_gt,
                scene_data=scene_data,
                names=names,
                args=args,
                formats=formats,
            )
            # Also produce an ablation-strip spotlight for the #1 top scene automatically!
            tag0, row0 = scenes[0]
            results["ablation_strip"] = _compose_ablation_strip_matplotlib(
                paper_dir=paper_dir,
                scene_tag=tag0,
                row=row0,
                ordered_specs=ordered_specs,
                include_gt=include_gt,
                sd=scene_data[Path(row0["image"])],
                names=names,
                args=args,
                formats=formats,
            )
    else:
        # Pure Pillow fallback when matplotlib is not installed
        rows_imgs = []
        for idx, (_, row) in enumerate(scenes, 1):
            p = Path(row["image"])
            sc_dir = panels_dir / f"{idx:02d}_{p.stem}"
            row_panels = [Image.open(fp).convert("RGB") for fp in sorted(sc_dir.glob("*.png"))]
            target_h = min(im.size[1] for im in row_panels)
            resized = [im.resize((round(im.size[0] * target_h / im.size[1]), target_h), Image.Resampling.LANCZOS) for im in row_panels]
            w_sum = sum(im.size[0] for im in resized) + 12 * (len(resized) - 1)
            row_canvas = Image.new("RGB", (w_sum, target_h), WHITE)
            x = 0
            for im in resized:
                row_canvas.paste(im, (x, 0))
                x += im.size[0] + 12
            rows_imgs.append(row_canvas)
        max_w = max(im.size[0] for im in rows_imgs)
        total_h = sum(im.size[1] for im in rows_imgs) + 14 * (len(rows_imgs) - 1)
        grid = Image.new("RGB", (max_w, total_h), WHITE)
        y = 0
        for im in rows_imgs:
            grid.paste(im, ((max_w - im.size[0]) // 2, y))
            y += im.size[1] + 14
        for fmt in formats:
            f = fmt.lower().lstrip(".")
            t = paper_dir / f"qualitative_comparison.{f}"
            if f in ("tif", "tiff"):
                grid.save(t, compression="tiff_lzw", dpi=(args.dpi, args.dpi))
            else:
                grid.save(t, dpi=(args.dpi, args.dpi))
            results["grid"].append(t)

    # 3. Write ready-to-paste LaTeX figure snippet & bilingual captions
    tex_path = paper_dir / "figure_latex.tex"
    _write_latex_snippet(tex_path, ordered_specs=ordered_specs, include_gt=include_gt, scenes=scenes, args=args)
    results["latex"].append(tex_path)
    return results
