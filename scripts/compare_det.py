#!/usr/bin/env python3
"""Compare two object-detection models image by image and render visual comparison panels.

Two ways to provide predictions:
  1. --weights-better / --weights-worse : Ultralytics weights (YOLO / RT-DETR),
     inference is run directly (requires `uv pip install ultralytics`).
  2. --pred-better / --pred-worse : folders of YOLO-format txt predictions
     (`cls cx cy w h conf`, normalized), so any framework (DETR, D-FINE,
     mmdet, ...) can be compared after exporting its predictions.

Ground truth: YOLO-format txt labels (`cls cx cy w h`, normalized).
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

from PIL import Image

# Ensure sibling `det_compare` package is importable regardless of current working directory
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from det_compare.io_utils import (
    folder_predict,
    label_path_for,
    list_images,
    parse_classes_arg,
    read_yolo_txt,
    resolve_dataset,
    ultralytics_predict,
)
from det_compare.matching import (
    accumulate_breakdown,
    compute_diff_masks,
    compute_subset_metrics,
    filter_by_classes,
    match,
)
from det_compare.report import RANK_KEY_OF, write_metrics_csv, write_summary_md
from det_compare.viz import render_sample


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = ap.add_argument_group("data")
    g.add_argument("--data", help="Ultralytics dataset yaml (uses --split)")
    g.add_argument("--split", default="val", help="split key in the yaml: val/test (default: val)")
    g.add_argument("--images", help="image folder (if no --data)")
    g.add_argument("--labels", help="GT label folder (default: images->labels sibling)")
    g.add_argument("--names", help="class names: comma list or a txt file, one per line")

    g = ap.add_argument_group("models")
    g.add_argument("--weights-better", help="Ultralytics weights for the improved model")
    g.add_argument("--weights-worse", help="Ultralytics weights for the baseline model")
    g.add_argument("--model-better-type", choices=("auto", "yolo", "rtdetr"), default="auto",
                   help="model loader type for --weights-better (default: auto)")
    g.add_argument("--model-worse-type", choices=("auto", "yolo", "rtdetr"), default="auto",
                   help="model loader type for --weights-worse (default: auto)")
    g.add_argument("--pred-better", help="folder of YOLO txt predictions with conf")
    g.add_argument("--pred-worse", help="folder of YOLO txt predictions with conf")
    g.add_argument("--name-better", default=None, help="display name for improved model")
    g.add_argument("--name-worse", default=None, help="display name for baseline model")

    g = ap.add_argument_group("evaluation & filtering")
    g.add_argument("--conf", type=float, default=0.25, help="score threshold (default: 0.25)")
    g.add_argument("--iou", type=float, default=0.5, help="IoU threshold for TP (default: 0.5)")
    g.add_argument("--nms-iou", type=float, default=0.7, help="NMS IoU for Ultralytics inference")
    g.add_argument("--imgsz", type=int, default=640, help="inference image size")
    g.add_argument("--device", default=None, help="inference device, e.g. 0 or cpu")
    g.add_argument("--batch", type=int, default=16, help="inference batch size")
    g.add_argument("--max-det", type=int, default=300, help="max detections per image")
    g.add_argument("--class-agnostic", action="store_true", help="ignore class when matching")
    g.add_argument("--classes", default=None, help="filter to specific class IDs or names (comma-separated)")
    g.add_argument("--scale", choices=("all", "small", "medium", "large"), default="all",
                   help="evaluate & rank on COCO area scale bucket (default: all)")
    g.add_argument("--min-gt", type=int, default=1, help="skip images with fewer active GT boxes (default: 1)")

    g = ap.add_argument_group("visualization & output")
    g.add_argument("--out", default="runs/compare_det_results", help="output root directory")
    g.add_argument("--run-name", default=None, help="custom run subdirectory name")
    g.add_argument("--topk", type=int, default=50, help="images rendered per ranking (default: 50)")
    g.add_argument("--rank", default="f1,recall,precision",
                   help="comma-separated rankings to render: f1,recall,precision,regression")
    g.add_argument("--include-worse", action="store_true",
                   help="also render worst regressions (d_f1 < 0) into by_regression/")
    g.add_argument("--diff-mode", choices=("keep-tp", "only-diff"), default="keep-tp",
                   help="how side_by_side_improvements renders boxes: keep-tp (default, keeps shared TPs) or only-diff")
    g.add_argument("--zoom-inset", action="store_true",
                   help="add automatic high-res zoom-in inset on the densest improvement/regression region")
    g.add_argument("--no-label", action="store_true", help="hide class text labels (useful for dense small-object scenes)")
    g.add_argument("--no-conf", action="store_true", help="hide confidence scores on box labels")
    g.add_argument("--no-bars", action="store_true", help="omit title bars and legend strips for clean paper layout")
    g.add_argument("--max-side", type=int, default=1280, help="resize panels so long side <= this (0 keeps original)")
    g.add_argument("--limit", type=int, default=0, help="only use the first N images (quick sanity check)")
    return ap


def _infer_model_name(explicit: str | None, weights: str | None, pred_dir: str | None) -> str:
    if explicit:
        return explicit
    src = Path(weights or pred_dir or "model")
    name = src.stem
    if name in ("best", "last"):
        name = src.parent.parent.name or name
    return name


def main(argv: list[str] | None = None) -> Path:
    ap = build_parser()
    args = ap.parse_args(argv)

    if not ((args.weights_better or args.pred_better) and (args.weights_worse or args.pred_worse)):
        sys.exit(
            "Give the better model (--weights-better or --pred-better) "
            "and the worse model (--weights-worse or --pred-worse)"
        )

    images_root, labels_root, names = resolve_dataset(args)
    selected_classes = parse_classes_arg(args.classes, names)

    images = list_images(images_root)
    if args.limit:
        images = images[:args.limit]
    if not images:
        sys.exit(f"No images under {images_root}")

    nb = _infer_model_name(args.name_better, args.weights_better, args.pred_better)
    nw = _infer_model_name(args.name_worse, args.weights_worse, args.pred_worse)
    run = args.run_name or f"{nb}-vs-{nw}-{dt.datetime.now():%Y%m%dT%H%M%S}"
    out = Path(args.out) / run
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.log").write_text(
        " ".join(sys.argv) + "\n\n" + "\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n",
        encoding="utf-8",
    )

    sizes: dict[Path, tuple[int, int]] = {}
    for p in images:
        with Image.open(p) as im:
            sizes[p] = im.size
    print(f"[compare] {len(images)} images, better={nb}, worse={nw}, scale={args.scale}, diff_mode={args.diff_mode}")

    pb = (
        folder_predict(Path(args.pred_better), images, images_root, sizes, args.conf)
        if args.pred_better
        else ultralytics_predict(args.weights_better, images, args, model_type=args.model_better_type)
    )
    pw = (
        folder_predict(Path(args.pred_worse), images, images_root, sizes, args.conf)
        if args.pred_worse
        else ultralytics_predict(args.weights_worse, images, args, model_type=args.model_worse_type)
    )

    rows: list[dict] = []
    cache: dict[Path, tuple] = {}
    tot_b, tot_w = [0, 0, 0], [0, 0, 0]
    by_class_b: dict[int, list[int]] = {}
    by_class_w: dict[int, list[int]] = {}
    by_scale_b: dict[str, list[int]] = {}
    by_scale_w: dict[str, list[int]] = {}

    for p in images:
        gt_raw = read_yolo_txt(label_path_for(p, images_root, labels_root), *sizes[p], with_conf=False)
        gt = filter_by_classes(gt_raw, selected_classes)
        b_pred = filter_by_classes(pb[p], selected_classes)
        w_pred = filter_by_classes(pw[p], selected_classes)

        mb = match(gt, b_pred, args.iou, args.class_agnostic)
        mw = match(gt, w_pred, args.iou, args.class_agnostic)
        sb = compute_subset_metrics(gt, b_pred, mb, scale=args.scale)
        sw = compute_subset_metrics(gt, w_pred, mw, scale=args.scale)

        if sb.n_gt < args.min_gt:
            continue

        tot_b[0] += sb.tp
        tot_b[1] += sb.fp
        tot_b[2] += sb.fn
        tot_w[0] += sw.tp
        tot_w[1] += sw.fp
        tot_w[2] += sw.fn

        accumulate_breakdown(gt, b_pred, mb, by_class_b, by_scale_b, gt_active=sb.gt_mask, pred_active=sb.pred_mask)
        accumulate_breakdown(gt, w_pred, mw, by_class_w, by_scale_w, gt_active=sw.gt_mask, pred_active=sw.pred_mask)

        diff = compute_diff_masks(
            gt, b_pred, mb, w_pred, mw, args.iou, args.class_agnostic,
            gt_active=sb.gt_mask, b_active=sb.pred_mask, w_active=sw.pred_mask,
        )
        cache[p] = (gt, b_pred, w_pred, mb, mw, sb, sw, diff)
        rows.append(
            dict(
                image=str(p),
                n_gt=sb.n_gt,
                b_tp=sb.tp,
                b_fp=sb.fp,
                b_fn=sb.fn,
                b_p=sb.p,
                b_r=sb.r,
                b_f1=sb.f1,
                w_tp=sw.tp,
                w_fp=sw.fp,
                w_fn=sw.fn,
                w_p=sw.p,
                w_r=sw.r,
                w_f1=sw.f1,
                d_f1=sb.f1 - sw.f1,
                d_recall=sb.r - sw.r,
                d_precision=sb.p - sw.p,
                fixed_fn=int(diff.fixed_gt.sum()),
                new_fn=int(diff.new_miss_gt.sum()),
                d_fp=sw.fp - sb.fp,
            )
        )

    write_metrics_csv(out / "metrics.csv", rows)

    rankings = [r.strip() for r in args.rank.split(",") if r.strip()]
    if args.include_worse and "regression" not in rankings:
        rankings.append("regression")
    for rk in rankings:
        if rk not in RANK_KEY_OF:
            sys.exit(f"Unsupported ranking '{rk}'. Valid options: {', '.join(RANK_KEY_OF)}")

    summary_tops: dict[str, list[dict]] = {}
    for rk in rankings:
        key = RANK_KEY_OF[rk]
        if rk == "regression":
            ranked = sorted(
                [r for r in rows if r[key] < 0],
                key=lambda r: (r[key], -(r["new_fn"] - r["d_fp"]), -r["n_gt"]),
            )[:args.topk]
            render_mode = "regression"
        else:
            ranked = sorted(
                [r for r in rows if r[key] > 0],
                key=lambda r: (r[key], r["fixed_fn"] + r["d_fp"], r["n_gt"]),
                reverse=True,
            )[:args.topk]
            render_mode = "improvement"

        d = out / f"by_{rk}"
        if d.exists():
            shutil.rmtree(d)
        for i, r in enumerate(ranked, 1):
            gt, b_pred, w_pred, mb, mw, sb, sw, diff = cache[Path(r["image"])]
            render_sample(
                r,
                d / f"{i:04d}",
                gt=gt,
                b_pred=b_pred,
                w_pred=w_pred,
                mb=mb,
                mw=mw,
                sb=sb,
                sw=sw,
                diff=diff,
                nb=nb,
                nw=nw,
                names=names,
                max_side=args.max_side,
                diff_mode=args.diff_mode,
                mode=render_mode,
                show_label=not args.no_label,
                show_conf=not args.no_conf,
                show_bars=not args.no_bars,
                zoom_inset=args.zoom_inset,
            )
        summary_tops[rk] = ranked[:10]
        print(f"[compare] by_{rk}: rendered {len(ranked)} images")

    write_summary_md(
        out / "SUMMARY.md",
        nb=nb,
        nw=nw,
        rows=rows,
        tot_b=tot_b,
        tot_w=tot_w,
        by_scale_b=by_scale_b,
        by_scale_w=by_scale_w,
        by_class_b=by_class_b,
        by_class_w=by_class_w,
        names=names,
        summary_tops=summary_tops,
        args=args,
        selected_classes=selected_classes,
    )
    print(f"[compare] done -> {out}")
    return out


if __name__ == "__main__":
    main()
