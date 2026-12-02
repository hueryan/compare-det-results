"""CSV and Markdown report writers (including per-scale and per-class breakdowns)."""
from __future__ import annotations

import csv
from pathlib import Path

from .matching import SCALE_ORDER, prf1

METRICS_FIELDS = [
    "image",
    "n_gt",
    "b_tp",
    "b_fp",
    "b_fn",
    "b_p",
    "b_r",
    "b_f1",
    "w_tp",
    "w_fp",
    "w_fn",
    "w_p",
    "w_r",
    "w_f1",
    "d_f1",
    "d_recall",
    "d_precision",
    "fixed_fn",
    "new_fn",
    "d_fp",
]

RANK_KEY_OF = {
    "f1": "d_f1",
    "recall": "d_recall",
    "precision": "d_precision",
    "regression": "d_f1",
}

SCALE_DISPLAY = {
    "small": "Small (<32²)",
    "medium": "Medium (32²–96²)",
    "large": "Large (≥96²)",
}


def write_metrics_csv(path: Path, rows: list[dict]) -> None:
    """Write per-image comparison metrics to CSV (handles empty `rows` safely)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=METRICS_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{r[k]:.4f}" if isinstance(r[k], float) else r[k]) for k in METRICS_FIELDS})


def _agg(triple: list[int]) -> tuple[float, float, float]:
    tp, fp, fn = triple
    return prf1(tp, fp, fn)


def write_summary_md(
    path: Path,
    *,
    nb: str,
    nw: str,
    rows: list[dict],
    tot_b: list[int],
    tot_w: list[int],
    by_scale_b: dict[str, list[int]],
    by_scale_w: dict[str, list[int]],
    by_class_b: dict[int, list[int]],
    by_class_w: dict[int, list[int]],
    names: list[str] | None,
    summary_tops: dict[str, list[dict]],
    args,
    selected_classes: set[int] | None,
) -> None:
    """Write SUMMARY.md with overall, per-scale, per-class, and top-sample tables."""
    pb, rb, fb = _agg(tot_b)
    pw, rw, fw = _agg(tot_w)
    better_imgs = sum(r["d_f1"] > 0 for r in rows)
    worse_imgs = sum(r["d_f1"] < 0 for r in rows)
    tie_imgs = len(rows) - better_imgs - worse_imgs

    filter_parts = [
        f"conf>={args.conf}",
        f"IoU>={args.iou}",
        "class-agnostic" if args.class_agnostic else "class-aware",
        f"scale={args.scale}",
        f"diff-mode={args.diff_mode}",
    ]
    if selected_classes is not None:
        cls_labels = [
            names[c] if names and 0 <= c < len(names) else str(c)
            for c in sorted(selected_classes)
        ]
        filter_parts.append(f"classes={','.join(cls_labels)}")

    lines = [
        f"# Detection comparison: {nb} vs {nw}",
        "",
        f"- images evaluated: {len(rows)} ({', '.join(filter_parts)})",
        f"- images where better model wins / loses / ties on F1: {better_imgs} / {worse_imgs} / {tie_imgs}",
        "",
        "## Overall",
        "",
        "| model | TP | FP | FN | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|---|",
        f"| {nb} (better) | {tot_b[0]} | {tot_b[1]} | {tot_b[2]} | {pb:.4f} | {rb:.4f} | {fb:.4f} |",
        f"| {nw} (worse) | {tot_w[0]} | {tot_w[1]} | {tot_w[2]} | {pw:.4f} | {rw:.4f} | {fw:.4f} |",
        "",
        "Note: these are fixed-threshold counts for picking visual examples, not mAP. "
        "Report mAP from your normal val script.",
        "",
    ]

    # Per-Scale breakdown table
    lines += [
        "## Breakdown by Object Scale (COCO Area)",
        "",
        "| scale | GT | Better TP/FP/FN | Worse TP/FP/FN | Better F1 | Worse F1 | ΔF1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for sc in SCALE_ORDER:
        sb = by_scale_b.get(sc, [0, 0, 0])
        sw = by_scale_w.get(sc, [0, 0, 0])
        n_gt = sb[0] + sb[2]
        if n_gt == 0 and sb[1] == 0 and sw[1] == 0:
            continue
        _, _, f1_b = _agg(sb)
        _, _, f1_w = _agg(sw)
        lines.append(
            f"| {SCALE_DISPLAY[sc]} | {n_gt} | {sb[0]}/{sb[1]}/{sb[2]} | {sw[0]}/{sw[1]}/{sw[2]} | "
            f"{f1_b:.4f} | {f1_w:.4f} | {f1_b - f1_w:+.4f} |"
        )
    lines.append("")

    # Per-Class breakdown table
    all_classes = sorted(set(by_class_b.keys()) | set(by_class_w.keys()))
    if all_classes:
        lines += [
            "## Breakdown by Class",
            "",
            "| class | GT | Better TP/FP/FN | Worse TP/FP/FN | Better F1 | Worse F1 | ΔF1 |",
            "|---|---|---|---|---|---|---|",
        ]
        for cid in all_classes:
            cb = by_class_b.get(cid, [0, 0, 0])
            cw = by_class_w.get(cid, [0, 0, 0])
            n_gt = cb[0] + cb[2]
            cname = names[cid] if names and 0 <= cid < len(names) else f"class_{cid}"
            _, _, f1_b = _agg(cb)
            _, _, f1_w = _agg(cw)
            lines.append(
                f"| {cname} ({cid}) | {n_gt} | {cb[0]}/{cb[1]}/{cb[2]} | {cw[0]}/{cw[1]}/{cw[2]} | "
                f"{f1_b:.4f} | {f1_w:.4f} | {f1_b - f1_w:+.4f} |"
            )
        lines.append("")

    # Top samples per ranking
    for rk, top in summary_tops.items():
        key = RANK_KEY_OF[rk]
        if rk == "regression":
            lines += [
                "## Top Regressions (Better Model Loses on F1)",
                "",
                "| rank | image | ΔF1 | new misses | FP reduction |",
                "|---|---|---|---|---|",
            ]
            for i, r in enumerate(top, 1):
                lines.append(
                    f"| {i:04d} | {Path(r['image']).name} | {r[key]:+.3f} | {r['new_fn']} | {r['d_fp']:+d} |"
                )
        else:
            lines += [
                f"## Top by {rk}",
                "",
                "| rank | image | Δ | recovered GT | FP reduction |",
                "|---|---|---|---|---|",
            ]
            for i, r in enumerate(top, 1):
                lines.append(
                    f"| {i:04d} | {Path(r['image']).name} | {r[key]:+.3f} | {r['fixed_fn']} | {r['d_fp']:+d} |"
                )
        lines.append("")

    lines += ["Colors: GT yellow · TP green · missed GT red dashed · false positive blue."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
