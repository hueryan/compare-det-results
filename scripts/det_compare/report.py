"""Multi-model CSV and Markdown report writers (including per-scale, per-class, and paper figure summary)."""
from __future__ import annotations

import csv
from pathlib import Path

from .io_utils import ModelSpec
from .matching import SCALE_ORDER, prf1
from .picker import CATEGORY_META

METRICS_FIELDS = [
    "image",
    "n_gt",
    "b_tp",
    "b_fp",
    "b_fn",
    "b_miscls",
    "b_p",
    "b_r",
    "b_f1",
    "w_tp",
    "w_fp",
    "w_fn",
    "w_miscls",
    "w_p",
    "w_r",
    "w_f1",
    "d_f1",
    "d_recall",
    "d_precision",
    "avg_d_f1",
    "avg_d_recall",
    "avg_d_precision",
    "n_baselines_beaten",
    "fixed_fn",
    "new_fn",
    "d_fp",
    "total_fixed_fn",
    "total_fixed_miscls",
    "total_removed_fp",
    "missed_score",
    "fp_score",
    "miscls_score",
    "n_gt_small",
    "small_d_f1",
    "small_fixed_fn",
]

SCALE_DISPLAY = {
    "small": "Small (<32²)",
    "medium": "Medium (32²–96²)",
    "large": "Large (≥96²)",
}


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    """Write per-image comparison metrics to CSV (handles empty `rows` safely)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=METRICS_FIELDS, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in METRICS_FIELDS})


def write_all_models_csv(path: Path, rows_per_model: list[dict], specs: list[ModelSpec]) -> None:
    """Write full per-image metrics for every evaluated model."""
    fields = ["image", "n_gt"]
    for spec in specs:
        s = spec.slug
        fields += [f"{s}_tp", f"{s}_fp", f"{s}_fn", f"{s}_miscls", f"{s}_p", f"{s}_r", f"{s}_f1"]
    fields += ["avg_d_f1", "n_baselines_beaten", "missed_score", "fp_score", "miscls_score", "small_d_f1"]

    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        wr.writeheader()
        for r in rows_per_model:
            wr.writerow({k: (f"{r[k]:.4f}" if isinstance(r.get(k), float) else r.get(k, "")) for k in fields})


def _agg(triple: list[int]) -> tuple[float, float, float]:
    tp, fp, fn = triple[:3]
    return prf1(tp, fp, fn)


def write_summary_md(
    path: Path,
    *,
    ours_spec: ModelSpec,
    baseline_specs: list[ModelSpec],
    rows: list[dict],
    totals_by_model: dict[str, list[int]],  # [tp, fp, fn, miscls]
    by_scale_by_model: dict[str, dict[str, list[int]]],
    by_class_by_model: dict[str, dict[int, list[int]]],
    names: list[str] | None,
    summary_tops: dict[str, list[dict]],
    paper_scenes: list[tuple[str, dict]],
    paper_outputs: dict[str, list[Path]],
    args,
    selected_classes: set[int] | None,
) -> None:
    """Write SUMMARY.md with multi-model overall, per-scale, per-class, top scenes, and paper figure details."""
    all_specs = [*baseline_specs, ours_spec]
    _, _, ours_f1 = _agg(totals_by_model[ours_spec.name])

    better_imgs = sum(r["avg_d_f1"] > 0 for r in rows)
    worse_imgs = sum(r["avg_d_f1"] < 0 for r in rows)
    tie_imgs = len(rows) - better_imgs - worse_imgs

    filter_parts = [
        f"conf>={args.conf}",
        f"IoU>={args.iou}",
        "class-agnostic" if args.class_agnostic else "class-aware",
        f"scale={args.scale}",
        f"style={args.style}",
        f"template={args.template}",
        f"callout={args.callout_style}",
    ]
    if selected_classes is not None:
        cls_labels = [names[c] if names and 0 <= c < len(names) else str(c) for c in sorted(selected_classes)]
        filter_parts.append(f"classes={','.join(cls_labels)}")

    lines = [
        f"# Detection Comparison: {ours_spec.name} vs {', '.join(s.name for s in baseline_specs)}",
        "",
        f"- images evaluated: {len(rows)} ({', '.join(filter_parts)})",
        f"- images where **{ours_spec.name}** wins / loses / ties vs avg baseline on F1: {better_imgs} / {worse_imgs} / {tie_imgs}",
        "",
        "## Overall Multi-Model Comparison",
        "",
        "| Model | TP | FP | FN | Miscls | Precision | Recall | F1 | ΔF1 vs Ours |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for spec in all_specs:
        t = totals_by_model[spec.name]
        p, r, f1 = _agg(t)
        delta_str = "**—**" if spec.is_ours else f"{ours_f1 - f1:+.4f}"
        label = (
            f"**{spec.name}**" if (spec.is_ours and spec.name.lower() == "ours")
            else (f"**{spec.name} (Ours)**" if spec.is_ours else spec.name)
        )
        lines.append(
            f"| {label} | {t[0]} | {t[1]} | {t[2]} | {t[3]} | {p:.4f} | {r:.4f} | {f1:.4f} | {delta_str} |"
        )

    lines += [
        "",
        "Note: these are fixed-threshold counts for picking visual examples and error analysis, not mAP. "
        "Report mAP from your standard evaluation script.",
        "",
    ]

    # Per-Scale breakdown table across all models
    lines += [
        "## Breakdown by Object Scale (COCO Area)",
        "",
        "| Scale | GT | " + " | ".join(f"{s.name} F1" for s in all_specs) + " |",
        "|---|---|" + "|".join(["---"] * len(all_specs)) + "|",
    ]
    for sc in SCALE_ORDER:
        ours_sc = by_scale_by_model[ours_spec.name].get(sc, [0, 0, 0])
        n_gt = ours_sc[0] + ours_sc[2]
        if n_gt == 0 and all(by_scale_by_model[s.name].get(sc, [0, 0, 0])[1] == 0 for s in all_specs):
            continue
        f1_cells = []
        for spec in all_specs:
            vals = by_scale_by_model[spec.name].get(sc, [0, 0, 0])
            _, _, f1_v = _agg(vals)
            f1_cells.append(f"**{f1_v:.4f}**" if spec.is_ours else f"{f1_v:.4f}")
        lines.append(f"| {SCALE_DISPLAY[sc]} | {n_gt} | " + " | ".join(f1_cells) + " |")
    lines.append("")

    # Per-Class breakdown table across all models
    all_classes = sorted({cid for m in by_class_by_model.values() for cid in m.keys()})
    if all_classes:
        lines += [
            "## Breakdown by Class",
            "",
            "| Class | GT | " + " | ".join(f"{s.name} F1" for s in all_specs) + " |",
            "|---|---|" + "|".join(["---"] * len(all_specs)) + "|",
        ]
        for cid in all_classes:
            ours_c = by_class_by_model[ours_spec.name].get(cid, [0, 0, 0])
            n_gt = ours_c[0] + ours_c[2]
            cname = names[cid] if names and 0 <= cid < len(names) else f"class_{cid}"
            f1_cells = []
            for spec in all_specs:
                vals = by_class_by_model[spec.name].get(cid, [0, 0, 0])
                _, _, f1_v = _agg(vals)
                f1_cells.append(f"**{f1_v:.4f}**" if spec.is_ours else f"{f1_v:.4f}")
            lines.append(f"| {cname} ({cid}) | {n_gt} | " + " | ".join(f1_cells) + " |")
        lines.append("")

    # Auto-composed paper figure summary
    if paper_scenes:
        lines += [
            "## Publication-Ready Figures (`paper_figures/`)",
            "",
            "| Scene | Tag | Image | Avg ΔF1 | Baselines Beaten | Recovered GT | Removed FP | Miscls Fixed |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for idx, (tag, r) in enumerate(paper_scenes):
            letter = chr(ord("a") + (idx % 26))
            lines.append(
                f"| ({letter}) | {tag} | {Path(r['image']).name} | {r['avg_d_f1']:+.3f} | "
                f"{r['n_baselines_beaten']}/{len(baseline_specs)} | {r['total_fixed_fn']} | "
                f"{r['total_removed_fp']} | {r['total_fixed_miscls']} |"
            )
        lines.append("")
        for key in ("grid", "ablation_strip", "latex"):
            for fp in paper_outputs.get(key, []):
                lines.append(f"- `{fp.relative_to(path.parent).as_posix()}`")
        lines.append("")

    # Top samples per narrative / metric ranking
    for rk, top in summary_tops.items():
        title_desc, key = CATEGORY_META[rk]
        lines += [
            f"## Top by `{rk}` ({title_desc})",
            "",
            "| Rank | Image | Score | Avg ΔF1 | Recovered GT | Removed FP | Miscls Fixed |",
            "|---|---|---|---|---|---|---|",
        ]
        for i, r in enumerate(top, 1):
            val = r[key]
            val_str = f"{val:+.3f}" if isinstance(val, float) else str(val)
            lines.append(
                f"| {i:04d} | {Path(r['image']).name} | {val_str} | {r['avg_d_f1']:+.3f} | "
                f"{r['total_fixed_fn']} | {r['total_removed_fp']} | {r['total_fixed_miscls']} |"
            )
        lines.append("")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
