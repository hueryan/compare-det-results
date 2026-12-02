#!/usr/bin/env python3
"""Compare 2 to N object-detection models and generate publication-ready qualitative figures.

Supports:
  1. Multi-model paper mode (recommended):
       --ours Ours=runs/ours/best.pt
       --baselines YOLOv8=runs/v8/best.pt RT-DETR=runs/rtdetr/best.pt D-FINE=preds/dfine
     (Mixes Ultralytics .pt weights and YOLO-format txt prediction folders seamlessly.)
  2. Two-model compatibility mode:
       --weights-better / --pred-better  and  --weights-worse / --pred-worse

Generates:
  - SUMMARY.md + metrics.csv + metrics_all_models.csv
  - Categorized sample folders: by_overall/, by_missed/, by_fp/, by_miscls/, by_small/, [by_regression/]
  - paper_figures/: composed multi-model × multi-scene publication figure (Vector PDF + 500 DPI PNG/TIFF),
    ablation zoom-strip figure (COMPAG Fig. 10 style), individual polished panels, and LaTeX caption snippet.
"""
from __future__ import annotations

import argparse
import datetime as dt
import shutil
import sys
from pathlib import Path

from PIL import Image

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from det_compare.io_utils import (
    label_path_for,
    list_images,
    load_model_predictions,
    parse_classes_arg,
    parse_model_specs,
    read_yolo_txt,
    resolve_dataset,
)
from det_compare.matching import (
    accumulate_breakdown,
    build_multi_model_callouts,
    compute_diff_masks,
    compute_subset_metrics,
    filter_by_classes,
    match,
)
from det_compare.paper_figure import compose_paper_figures
from det_compare.picker import CATEGORY_META, pick_paper_scenes, rank_rows_for_category
from det_compare.report import write_all_models_csv, write_metrics_csv, write_summary_md
from det_compare.viz import render_multi_model_sample


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = ap.add_argument_group("data")
    g.add_argument("--data", help="Ultralytics dataset yaml (uses --split)")
    g.add_argument("--split", default="val", help="split key in the yaml: val/test (default: val)")
    g.add_argument("--images", help="image folder (if no --data)")
    g.add_argument("--labels", help="GT label folder (default: images->labels sibling)")
    g.add_argument("--names", help="class names: comma list or a txt file, one per line")

    g = ap.add_argument_group("models (multi-model recommended; legacy 2-model also supported)")
    g.add_argument("--ours", help="your improved model: 'Name=path' or 'path' (.pt weights or YOLO txt folder; optional @yolo/@rtdetr)")
    g.add_argument("--baselines", nargs="+", help="one or more baseline/SOTA models: 'Name1=path1' 'Name2=path2' ...")
    g.add_argument("--weights-better", help="[2-model compat] Ultralytics weights for improved model")
    g.add_argument("--weights-worse", help="[2-model compat] Ultralytics weights for baseline model")
    g.add_argument("--model-better-type", choices=("auto", "yolo", "rtdetr"), default="auto",
                   help="model loader type for --ours / --weights-better (default: auto)")
    g.add_argument("--model-worse-type", choices=("auto", "yolo", "rtdetr"), default="auto",
                   help="model loader type for --baselines / --weights-worse (default: auto)")
    g.add_argument("--pred-better", help="[2-model compat] folder of YOLO txt predictions with conf")
    g.add_argument("--pred-worse", help="[2-model compat] folder of YOLO txt predictions with conf")
    g.add_argument("--name-better", default=None, help="override display name for improved model")
    g.add_argument("--name-worse", default=None, help="override display name for single baseline model")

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

    g = ap.add_argument_group("publication figure & visual styling")
    g.add_argument("--style", choices=("paper", "debug"), default="paper",
                   help="visual style: paper (default, real det boxes + red diff highlights) or debug (TP/FN/FP)")
    g.add_argument("--keep-debug", action="store_true",
                   help="also save classic TP/FN/FP debug panels alongside paper visuals")
    g.add_argument("--template", choices=("model-rows", "scene-rows", "ablation-strip"), default="model-rows",
                   help="paper figure layout: model-rows (AIIA Fig.16/24), scene-rows (CVPR), ablation-strip (COMPAG Fig.10)")
    g.add_argument("--det-color", choices=("blue", "green", "teal", "by-class"), default="blue",
                   help="normal detection box color in paper mode (default: blue)")
    g.add_argument("--callout-style", choices=("red", "typed", "circle"), default="red",
                   help="difference highlight style: red (unified red box), typed (FN red/FP orange/Miscls purple), circle (red ellipse)")
    g.add_argument("--callout-tag", choices=("number", "arrow", "none"), default="number",
                   help="difference annotation tag: number (circled 1,2,3), arrow (Missed/FP arrow), or none")
    g.add_argument("--ours-callout-color", choices=("red", "green"), default="red",
                   help="callout box color on Ours panel: red (unified location sync) or green (improved emphasis)")
    g.add_argument("--max-callouts", type=int, default=6,
                   help="maximum difference callouts highlighted per image to prevent clutter (default: 6)")
    g.add_argument("--label-style", choices=("outline", "pill", "none"), default="outline",
                   help="detection text label style: outline (floating outlined text, minimal occlusion), pill, or none")
    g.add_argument("--conf-only", action="store_true",
                   help="show only confidence score on detection boxes (e.g. '0.85', matching single-class papers)")
    g.add_argument("--no-label", action="store_true", help="hide all text labels on detection boxes")
    g.add_argument("--no-conf", action="store_true", help="hide confidence scores on detection boxes")
    g.add_argument("--no-gt-panel", action="store_true", help="omit Ground Truth column/row from paper figures")
    g.add_argument("--subfig-only", action="store_true", help="use bare '(a)', '(b)' subfigure labels without names")
    g.add_argument("--no-legend", action="store_true", help="omit legend bar at bottom of paper figures")
    g.add_argument("--no-bars", action="store_true", help="omit captions and legend strips on per-sample strips")
    g.add_argument("--zoom-inset", action="store_true",
                   help="add dashed corner zoom-in inset on the densest difference cluster (AIIA Fig.16 style)")
    g.add_argument("--zoom-strip", action="store_true",
                   help="attach a zero-occlusion zoomed crop strip below each panel (COMPAG Fig.10 style)")
    g.add_argument("--diff-mode", choices=("keep-tp", "only-diff"), default="keep-tp",
                   help="[debug style] how debug diff panel renders boxes (default: keep-tp)")

    g = ap.add_argument_group("paper grid composition & output")
    g.add_argument("--out", default="runs/compare_det_results", help="output root directory")
    g.add_argument("--run-name", default=None, help="custom run subdirectory name")
    g.add_argument("--topk", type=int, default=15, help="samples rendered per category folder (default: 15)")
    g.add_argument("--rank", default="overall,missed,fp,miscls,small",
                   help="comma-separated categories: overall,missed,fp,miscls,small,f1,recall,precision,regression")
    g.add_argument("--include-worse", action="store_true",
                   help="also render worst regressions (Ours loses on F1) into by_regression/")
    g.add_argument("--paper-scenes-count", type=int, default=3,
                   help="number of diverse scenes auto-picked for paper_figures/qualitative_comparison (0 disables, default: 3)")
    g.add_argument("--paper-scenes", default=None,
                   help="manually specify scenes for paper grid: 'img1.jpg,img2.jpg' or 'Missed=img1.jpg,FP=img2.jpg'")
    g.add_argument("--export-formats", default="png,pdf,tif",
                   help="output formats for paper figures: comma-separated png,pdf,tif (default: png,pdf,tif)")
    g.add_argument("--dpi", type=int, default=500, help="export DPI for PNG/TIFF paper figures (default: 500, Elsevier standard)")
    g.add_argument("--max-side", type=int, default=1280, help="resize per-sample browsing panels so long side <= this (0 keeps original)")
    g.add_argument("--limit", type=int, default=0, help="only evaluate the first N images (quick sanity check)")
    return ap


def main(argv: list[str] | None = None) -> Path:
    ap = build_parser()
    args = ap.parse_args(argv)

    ours_spec, baseline_specs = parse_model_specs(args)
    all_specs = [*baseline_specs, ours_spec]
    primary_base = baseline_specs[0]

    images_root, labels_root, names = resolve_dataset(args)
    selected_classes = parse_classes_arg(args.classes, names)

    images = list_images(images_root)
    if args.limit:
        images = images[:args.limit]
    if not images:
        sys.exit(f"No images under {images_root}")

    if len(baseline_specs) == 1:
        default_run = f"{ours_spec.slug}-vs-{primary_base.slug}-{dt.datetime.now():%Y%m%dT%H%M%S}"
    else:
        default_run = f"{ours_spec.slug}-vs-{len(baseline_specs)}models-{dt.datetime.now():%Y%m%dT%H%M%S}"
    out = Path(args.out) / (args.run_name or default_run)
    out.mkdir(parents=True, exist_ok=True)
    (out / "run.log").write_text(
        " ".join(sys.argv) + "\n\n" + "\n".join(f"{k}: {v}" for k, v in vars(args).items()) + "\n",
        encoding="utf-8",
    )

    sizes: dict[Path, tuple[int, int]] = {}
    for p in images:
        with Image.open(p) as im:
            sizes[p] = im.size

    print(
        f"[compare] {len(images)} images | ours={ours_spec.name} | "
        f"baselines=[{', '.join(s.name for s in baseline_specs)}] | template={args.template}"
    )

    raw_preds: dict[str, dict[Path, object]] = {}
    for spec in all_specs:
        print(f"[compare] loading predictions for {spec.name} ({'dir' if spec.is_pred_dir else 'weights'})...")
        raw_preds[spec.name] = load_model_predictions(spec, images, images_root, sizes, args)

    rows: list[dict] = []
    rows_all_models: list[dict] = []
    scene_data: dict[Path, dict] = {}
    totals_by_model: dict[str, list[int]] = {s.name: [0, 0, 0, 0] for s in all_specs}
    by_class_by_model: dict[str, dict[int, list[int]]] = {s.name: {} for s in all_specs}
    by_scale_by_model: dict[str, dict[str, list[int]]] = {s.name: {} for s in all_specs}

    for p in images:
        gt_raw = read_yolo_txt(label_path_for(p, images_root, labels_root), *sizes[p], with_conf=False)
        gt = filter_by_classes(gt_raw, selected_classes)

        preds_img: dict[str, object] = {}
        matches_img: dict[str, object] = {}
        stats_img: dict[str, object] = {}
        small_stats_img: dict[str, object] = {}

        for spec in all_specs:
            pred = filter_by_classes(raw_preds[spec.name][p], selected_classes)
            m = match(gt, pred, args.iou, args.class_agnostic)
            st = compute_subset_metrics(gt, pred, m, scale=args.scale)
            st_small = compute_subset_metrics(gt, pred, m, scale="small")
            preds_img[spec.name] = pred
            matches_img[spec.name] = m
            stats_img[spec.name] = st
            small_stats_img[spec.name] = st_small

        ours_st = stats_img[ours_spec.name]
        if ours_st.n_gt < args.min_gt:
            continue

        for spec in all_specs:
            st = stats_img[spec.name]
            t = totals_by_model[spec.name]
            t[0] += st.tp
            t[1] += st.fp
            t[2] += st.fn
            t[3] += st.miscls
            accumulate_breakdown(
                gt,
                preds_img[spec.name],
                matches_img[spec.name],
                by_class_by_model[spec.name],
                by_scale_by_model[spec.name],
                gt_active=st.gt_mask,
                pred_active=st.pred_mask,
            )

        ours_m = matches_img[ours_spec.name]
        ours_pred = preds_img[ours_spec.name]
        diffs_by_base = {}
        baseline_entries = []
        d_f1s, d_recs, d_precs = [], [], []
        n_beaten = 0
        total_fixed_fn = 0
        total_fixed_miscls = 0
        total_removed_fp = 0
        small_d_f1s = []
        small_fixed_fn = 0

        for b_spec in baseline_specs:
            b_st = stats_img[b_spec.name]
            b_m = matches_img[b_spec.name]
            b_pred = preds_img[b_spec.name]
            diff = compute_diff_masks(
                gt,
                ours_pred,
                ours_m,
                b_pred,
                b_m,
                args.iou,
                args.class_agnostic,
                gt_active=ours_st.gt_mask,
                b_active=ours_st.pred_mask,
                w_active=b_st.pred_mask,
            )
            diffs_by_base[b_spec.name] = diff
            baseline_entries.append((b_spec.name, b_pred, b_m, diff))

            df1 = ours_st.f1 - b_st.f1
            d_f1s.append(df1)
            d_recs.append(ours_st.r - b_st.r)
            d_precs.append(ours_st.p - b_st.p)
            if df1 > 1e-6:
                n_beaten += 1
            total_fixed_fn += int(diff.fixed_fn_only.sum())
            total_fixed_miscls += int(diff.fixed_miscls_gt.sum())
            total_removed_fp += int((diff.removed_fp & ~b_m.pred_miscls).sum())

            ours_sm = small_stats_img[ours_spec.name]
            b_sm = small_stats_img[b_spec.name]
            small_d_f1s.append(ours_sm.f1 - b_sm.f1)
            small_fixed_fn += int((ours_m.gt_hit & ~b_m.gt_hit & ours_sm.gt_mask).sum())

        callouts = build_multi_model_callouts(
            gt,
            ours_spec.name,
            ours_pred,
            ours_m,
            baseline_entries,
            iou_thr=args.iou,
            max_callouts=args.max_callouts,
            mode="improvement",
        )
        reg_callouts = build_multi_model_callouts(
            gt,
            ours_spec.name,
            ours_pred,
            ours_m,
            baseline_entries,
            iou_thr=args.iou,
            max_callouts=args.max_callouts,
            mode="regression",
        )

        scene_data[p] = dict(
            gt=gt,
            gt_active=ours_st.gt_mask,
            preds=preds_img,
            matches=matches_img,
            stats=stats_img,
            diffs=diffs_by_base,
            callouts=callouts,
            reg_callouts=reg_callouts,
        )

        p_base_st = stats_img[primary_base.name]
        p_diff = diffs_by_base[primary_base.name]
        avg_d_f1 = float(sum(d_f1s) / len(d_f1s))
        avg_d_rec = float(sum(d_recs) / len(d_recs))
        avg_d_prec = float(sum(d_precs) / len(d_precs))
        avg_small_d_f1 = float(sum(small_d_f1s) / len(small_d_f1s))

        row = dict(
            image=str(p),
            n_gt=ours_st.n_gt,
            b_tp=ours_st.tp,
            b_fp=ours_st.fp,
            b_fn=ours_st.fn,
            b_miscls=ours_st.miscls,
            b_p=ours_st.p,
            b_r=ours_st.r,
            b_f1=ours_st.f1,
            w_tp=p_base_st.tp,
            w_fp=p_base_st.fp,
            w_fn=p_base_st.fn,
            w_miscls=p_base_st.miscls,
            w_p=p_base_st.p,
            w_r=p_base_st.r,
            w_f1=p_base_st.f1,
            d_f1=ours_st.f1 - p_base_st.f1,
            d_recall=ours_st.r - p_base_st.r,
            d_precision=ours_st.p - p_base_st.p,
            avg_d_f1=avg_d_f1,
            avg_d_recall=avg_d_rec,
            avg_d_precision=avg_d_prec,
            n_baselines_beaten=n_beaten,
            fixed_fn=int(p_diff.fixed_gt.sum()),
            new_fn=int(p_diff.new_miss_gt.sum()),
            d_fp=p_base_st.fp - ours_st.fp,
            total_fixed_fn=total_fixed_fn,
            total_fixed_miscls=total_fixed_miscls,
            total_removed_fp=total_removed_fp,
            missed_score=total_fixed_fn,
            fp_score=total_removed_fp,
            miscls_score=total_fixed_miscls,
            n_gt_small=small_stats_img[ours_spec.name].n_gt,
            small_d_f1=avg_small_d_f1,
            small_fixed_fn=small_fixed_fn,
        )
        rows.append(row)

        full_row = {
            "image": str(p),
            "n_gt": ours_st.n_gt,
            "avg_d_f1": avg_d_f1,
            "n_baselines_beaten": n_beaten,
            "missed_score": total_fixed_fn,
            "fp_score": total_removed_fp,
            "miscls_score": total_fixed_miscls,
            "small_d_f1": avg_small_d_f1,
        }
        for spec in all_specs:
            st = stats_img[spec.name]
            s = spec.slug
            full_row.update({
                f"{s}_tp": st.tp,
                f"{s}_fp": st.fp,
                f"{s}_fn": st.fn,
                f"{s}_miscls": st.miscls,
                f"{s}_p": st.p,
                f"{s}_r": st.r,
                f"{s}_f1": st.f1,
            })
        rows_all_models.append(full_row)

    write_metrics_csv(out / "metrics.csv", rows)
    write_all_models_csv(out / "metrics_all_models.csv", rows_all_models, all_specs)

    rankings = [r.strip() for r in args.rank.split(",") if r.strip()]
    if args.include_worse and "regression" not in rankings:
        rankings.append("regression")
    for rk in rankings:
        if rk not in CATEGORY_META:
            sys.exit(f"Unsupported ranking '{rk}'. Valid options: {', '.join(CATEGORY_META)}")

    summary_tops: dict[str, list[dict]] = {}
    for rk in rankings:
        ranked = rank_rows_for_category(rows, rk, args.topk)
        d = out / f"by_{rk}"
        if d.exists():
            shutil.rmtree(d)
        render_mode = "regression" if rk == "regression" else "improvement"
        for i, r in enumerate(ranked, 1):
            sd = scene_data[Path(r["image"])]
            render_multi_model_sample(
                r,
                d / f"{i:04d}",
                gt=sd["gt"],
                gt_active=sd["gt_active"],
                ours_spec=ours_spec,
                baseline_specs=baseline_specs,
                preds_by_model=sd["preds"],
                matches_by_model=sd["matches"],
                stats_by_model=sd["stats"],
                diffs_by_baseline=sd["diffs"],
                callouts=sd["reg_callouts"] if render_mode == "regression" else sd["callouts"],
                names=names,
                args=args,
                mode=render_mode,
            )
        summary_tops[rk] = ranked[:10]
        print(f"[compare] by_{rk}: rendered {len(ranked)} images")

    # Compose publication-ready multi-model × multi-scene paper figures
    explicit_scenes = [s.strip() for s in args.paper_scenes.split(",") if s.strip()] if args.paper_scenes else None
    paper_scenes = pick_paper_scenes(rows, explicit_scenes=explicit_scenes, count=args.paper_scenes_count)
    paper_outputs: dict[str, list[Path]] = {}
    if paper_scenes:
        paper_outputs = compose_paper_figures(
            out,
            scenes=paper_scenes,
            ours_spec=ours_spec,
            baseline_specs=baseline_specs,
            scene_data=scene_data,
            names=names,
            args=args,
        )
        print(f"[compare] paper_figures: composed {len(paper_scenes)} scenes -> {out / 'paper_figures'}")

    write_summary_md(
        out / "SUMMARY.md",
        ours_spec=ours_spec,
        baseline_specs=baseline_specs,
        rows=rows,
        totals_by_model=totals_by_model,
        by_scale_by_model=by_scale_by_model,
        by_class_by_model=by_class_by_model,
        names=names,
        summary_tops=summary_tops,
        paper_scenes=paper_scenes,
        paper_outputs=paper_outputs,
        args=args,
        selected_classes=selected_classes,
    )
    print(f"[compare] done -> {out}")
    return out


if __name__ == "__main__":
    main()
