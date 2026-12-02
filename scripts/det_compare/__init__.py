"""Modular object-detection model comparison and visualization package."""

from .io_utils import (
    IMG_EXTS,
    folder_predict,
    label_path_for,
    list_images,
    parse_classes_arg,
    read_yolo_txt,
    resolve_dataset,
    ultralytics_predict,
    write_yolo_txt,
)
from .matching import (
    MEDIUM_MAX_AREA,
    SMALL_MAX_AREA,
    DiffMasks,
    Match,
    SubsetStats,
    accumulate_breakdown,
    box_areas,
    box_scale_label,
    compute_diff_masks,
    compute_subset_metrics,
    filter_by_classes,
    iou_matrix,
    match,
)
from .report import METRICS_FIELDS, write_metrics_csv, write_summary_md
from .viz import render_sample

__all__ = [
    "IMG_EXTS",
    "SMALL_MAX_AREA",
    "MEDIUM_MAX_AREA",
    "METRICS_FIELDS",
    "Match",
    "SubsetStats",
    "DiffMasks",
    "read_yolo_txt",
    "write_yolo_txt",
    "list_images",
    "label_path_for",
    "resolve_dataset",
    "parse_classes_arg",
    "ultralytics_predict",
    "folder_predict",
    "iou_matrix",
    "match",
    "box_areas",
    "box_scale_label",
    "filter_by_classes",
    "compute_subset_metrics",
    "compute_diff_masks",
    "accumulate_breakdown",
    "render_sample",
    "write_metrics_csv",
    "write_summary_md",
]
