"""Automatic categorized scene selection for qualitative paper figures."""
from __future__ import annotations

from pathlib import Path

CATEGORY_META = {
    "overall": ("Overall improvement", "avg_d_f1"),
    "missed": ("Missed detection recovery", "missed_score"),
    "fp": ("False positive suppression", "fp_score"),
    "miscls": ("Misclassification fix", "miscls_score"),
    "small": ("Small-object detection", "small_d_f1"),
    "f1": ("F1 gain", "d_f1"),
    "recall": ("Recall gain", "d_recall"),
    "precision": ("Precision gain", "d_precision"),
    "regression": ("Failure / regression", "d_f1"),
}


def rank_rows_for_category(rows: list[dict], category: str, topk: int) -> list[dict]:
    """Return top-K ranked image rows for a specific narrative/metric category."""
    if category == "regression":
        cands = [r for r in rows if r["d_f1"] < 0]
        cands.sort(key=lambda r: (r["d_f1"], -(r["new_fn"] - r["d_fp"]), -r["n_gt"]))
        return cands[:topk]

    if category == "overall":
        cands = [r for r in rows if r["avg_d_f1"] > 0]
        cands.sort(
            key=lambda r: (r["n_baselines_beaten"], r["avg_d_f1"], r["total_fixed_fn"] + r["total_removed_fp"], r["n_gt"]),
            reverse=True,
        )
        return cands[:topk]

    if category == "missed":
        cands = [r for r in rows if r["missed_score"] > 0]
        cands.sort(
            key=lambda r: (r["missed_score"], r["n_baselines_beaten"], r["avg_d_recall"], r["avg_d_f1"]),
            reverse=True,
        )
        return cands[:topk]

    if category == "fp":
        cands = [r for r in rows if r["fp_score"] > 0]
        cands.sort(
            key=lambda r: (r["fp_score"], r["n_baselines_beaten"], r["avg_d_precision"], r["avg_d_f1"]),
            reverse=True,
        )
        return cands[:topk]

    if category == "miscls":
        cands = [r for r in rows if r["miscls_score"] > 0]
        cands.sort(
            key=lambda r: (r["miscls_score"], r["n_baselines_beaten"], r["avg_d_f1"]),
            reverse=True,
        )
        return cands[:topk]

    if category == "small":
        cands = [r for r in rows if r["n_gt_small"] > 0 and r["small_d_f1"] > 0]
        cands.sort(
            key=lambda r: (r["small_d_f1"], r["small_fixed_fn"], r["n_gt_small"]),
            reverse=True,
        )
        return cands[:topk]

    key = CATEGORY_META[category][1]
    cands = [r for r in rows if r[key] > 0]
    cands.sort(key=lambda r: (r[key], r["fixed_fn"] + r["d_fp"], r["n_gt"]), reverse=True)
    return cands[:topk]


def pick_paper_scenes(
    rows: list[dict],
    *,
    explicit_scenes: list[str] | None = None,
    count: int = 3,
    preferred_categories: tuple[str, ...] = ("missed", "fp", "small", "miscls", "overall"),
) -> list[tuple[str, dict]]:
    """Select diverse, non-duplicate representative scenes for the composed paper figure.

    Returns list of (scene_tag, row_dict).
    """
    if explicit_scenes:
        by_name = {Path(r["image"]).name: r for r in rows}
        by_stem = {Path(r["image"]).stem: r for r in rows}
        by_full = {r["image"]: r for r in rows}
        chosen: list[tuple[str, dict]] = []
        for idx, token in enumerate(explicit_scenes, 1):
            tok = token.strip()
            label = f"Scene {idx}"
            if "=" in tok:
                left, right = tok.split("=", 1)
                if left.strip() and right.strip():
                    label, tok = left.strip(), right.strip()
            row = by_full.get(tok) or by_name.get(tok) or by_stem.get(tok)
            if row is not None:
                chosen.append((label, row))
        return chosen

    if count <= 0 or not rows:
        return []

    chosen = []
    used_images: set[str] = set()

    # Pass 1: pick the strongest unique representative from each narrative category
    for cat in preferred_categories:
        if len(chosen) >= count:
            break
        ranked = rank_rows_for_category(rows, cat, topk=len(rows))
        for r in ranked:
            if r["image"] not in used_images:
                used_images.add(r["image"])
                chosen.append((CATEGORY_META[cat][0], r))
                break

    # Pass 2: if still fewer than `count`, backfill from `overall` / `f1`
    if len(chosen) < count:
        for r in rank_rows_for_category(rows, "overall", topk=len(rows)):
            if len(chosen) >= count:
                break
            if r["image"] not in used_images:
                used_images.add(r["image"])
                chosen.append((f"Scene {len(chosen) + 1}", r))

    return chosen
