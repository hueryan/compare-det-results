"""Dataset resolution, multi-model spec parsing, YOLO txt I/O, and prediction loaders."""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
WEIGHT_EXTS = {".pt", ".pth", ".onnx", ".engine", ".tflite"}


@dataclass
class ModelSpec:
    """Specification for one evaluated detector (weights file or prediction folder)."""
    name: str
    path: str
    is_ours: bool = False
    model_type: str = "auto"  # auto | yolo | rtdetr (used only for weight files)

    @property
    def is_pred_dir(self) -> bool:
        p = Path(self.path)
        if p.is_dir():
            return True
        if p.suffix.lower() in WEIGHT_EXTS:
            return False
        return not p.is_file()

    @property
    def slug(self) -> str:
        s = re.sub(r"[^A-Za-z0-9._-]+", "_", self.name.strip()).strip("_")
        return s or "model"


def infer_model_name(explicit: str | None, path_str: str) -> str:
    if explicit:
        return explicit.strip()
    src = Path(path_str)
    name = src.stem if src.suffix else src.name
    if name in ("best", "last"):
        parent = src.parent
        if parent.name == "weights" and parent.parent.name:
            name = parent.parent.name
        elif parent.name:
            name = parent.name
    return name or "model"


def parse_single_model_spec(raw: str, *, is_ours: bool = False, default_type: str = "auto") -> ModelSpec:
    """Parse 'Name=path' or 'path' (optionally with '@yolo' / '@rtdetr' suffix) into a ModelSpec."""
    token = raw.strip()
    model_type = default_type
    for suffix in ("@yolo", "@rtdetr", "@auto"):
        if token.lower().endswith(suffix):
            model_type = suffix[1:]
            token = token[:-len(suffix)].strip()
            break

    # Split Name=path carefully (ignore Windows drive letters like C:\...)
    if "=" in token:
        left, right = token.split("=", 1)
        if left.strip() and right.strip():
            return ModelSpec(name=left.strip(), path=right.strip(), is_ours=is_ours, model_type=model_type)

    return ModelSpec(name=infer_model_name(None, token), path=token, is_ours=is_ours, model_type=model_type)


def parse_model_specs(args) -> tuple[ModelSpec, list[ModelSpec]]:
    """Resolve (ours_spec, baseline_specs) from either multi-model or legacy 2-model CLI flags."""
    ours_spec: ModelSpec | None = None
    baselines: list[ModelSpec] = []

    if getattr(args, "ours", None):
        ours_spec = parse_single_model_spec(
            args.ours,
            is_ours=True,
            default_type=getattr(args, "model_better_type", "auto"),
        )
        if getattr(args, "name_better", None):
            ours_spec.name = args.name_better

    if getattr(args, "baselines", None):
        for item in args.baselines:
            baselines.append(
                parse_single_model_spec(
                    item,
                    is_ours=False,
                    default_type=getattr(args, "model_worse_type", "auto"),
                )
            )

    # Legacy 2-model flags remain 100% supported
    if ours_spec is None and (getattr(args, "weights_better", None) or getattr(args, "pred_better", None)):
        raw_better = args.weights_better or args.pred_better
        ours_spec = ModelSpec(
            name=infer_model_name(getattr(args, "name_better", None), raw_better),
            path=raw_better,
            is_ours=True,
            model_type=getattr(args, "model_better_type", "auto"),
        )

    if not baselines and (getattr(args, "weights_worse", None) or getattr(args, "pred_worse", None)):
        raw_worse = args.weights_worse or args.pred_worse
        baselines.append(
            ModelSpec(
                name=infer_model_name(getattr(args, "name_worse", None), raw_worse),
                path=raw_worse,
                is_ours=False,
                model_type=getattr(args, "model_worse_type", "auto"),
            )
        )

    if ours_spec is None or not baselines:
        sys.exit(
            "Provide your model and at least one baseline:\n"
            "  Multi-model: --ours Ours=<weights_or_pred_dir> --baselines ModelA=<path> ModelB=<path>\n"
            "  Two-model:   --weights-better/--pred-better and --weights-worse/--pred-worse"
        )

    # Ensure unique model display names
    seen: dict[str, int] = {}
    for spec in [*baselines, ours_spec]:
        base_name = spec.name
        count = seen.get(base_name, 0)
        if count > 0:
            spec.name = f"{base_name}_{count + 1}"
        seen[base_name] = count + 1

    return ours_spec, baselines


def read_yolo_txt(path: Path, w: int, h: int, with_conf: bool) -> np.ndarray:
    """Read YOLO txt file and return array (N, 6): cls, x1, y1, x2, y2, conf."""
    rows = []
    if path.is_file():
        for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.split()
            if len(parts) < 5:
                continue
            cls_id = int(float(parts[0]))
            cx, cy, bw, bh = map(float, parts[1:5])
            conf = float(parts[5]) if with_conf and len(parts) > 5 else 1.0
            rows.append([
                cls_id,
                (cx - bw / 2.0) * w,
                (cy - bh / 2.0) * h,
                (cx + bw / 2.0) * w,
                (cy + bh / 2.0) * h,
                conf,
            ])
    return np.array(rows, dtype=float).reshape(-1, 6)


def write_yolo_txt(path: Path, boxes: np.ndarray, w: int, h: int, with_conf: bool = True) -> None:
    """Write pixel xyxy boxes (N, 6) to normalized YOLO txt format."""
    lines = []
    inv_w = 1.0 / max(float(w), 1.0)
    inv_h = 1.0 / max(float(h), 1.0)
    for row in boxes:
        cls_id, x1, y1, x2, y2, conf = row
        bw = max(0.0, x2 - x1) * inv_w
        bh = max(0.0, y2 - y1) * inv_h
        cx = ((x1 + x2) * 0.5) * inv_w
        cy = ((y1 + y2) * 0.5) * inv_h
        if with_conf:
            lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} {conf:.6f}")
        else:
            lines.append(f"{int(cls_id)} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def list_images(src: Path) -> list[Path]:
    """Recursively list supported images under `src`, sorted deterministically."""
    if not src.exists():
        return []
    return sorted(p for p in src.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS)


def label_path_for(img: Path, images_root: Path, labels_root: Path | None) -> Path:
    """Resolve the ground-truth YOLO label path corresponding to an image."""
    rel = img.relative_to(images_root).with_suffix(".txt")
    if labels_root is not None:
        return labels_root / rel
    parts = list(img.with_suffix(".txt").parts)
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return Path(*parts)
    return img.with_suffix(".txt")


def resolve_dataset(args) -> tuple[Path, Path | None, list[str] | None]:
    """Return (images_root, labels_root, class_names) from CLI arguments."""
    names: list[str] | None = None
    if args.names:
        names_path = Path(args.names)
        if names_path.is_file():
            names = [s.strip() for s in names_path.read_text(encoding="utf-8").splitlines() if s.strip()]
        else:
            names = [s.strip() for s in args.names.split(",") if s.strip()]

    if args.data:
        try:
            import yaml
        except ImportError:
            sys.exit("pyyaml is required when using --data: uv pip install pyyaml")

        data_path = Path(args.data)
        cfg = yaml.safe_load(data_path.read_text(encoding="utf-8"))
        root = Path(cfg.get("path", data_path.parent))
        if not root.is_absolute():
            root = (data_path.parent / root).resolve()
        if args.split not in cfg:
            sys.exit(f"Split '{args.split}' not found in {data_path}")
        split = cfg[args.split]
        split = split[0] if isinstance(split, list) else split
        images = Path(split) if Path(split).is_absolute() else root / split
        if names is None:
            raw_names = cfg.get("names")
            if isinstance(raw_names, dict):
                names = [str(raw_names[k]) for k in sorted(raw_names)]
            elif isinstance(raw_names, list):
                names = [str(x) for x in raw_names]
        return images, (Path(args.labels) if args.labels else None), names

    if not args.images:
        sys.exit("Need --data <dataset.yaml> or --images <dir>")
    return Path(args.images), (Path(args.labels) if args.labels else None), names


def parse_classes_arg(classes_arg: str | None, names: list[str] | None) -> set[int] | None:
    """Parse --classes (comma-separated IDs or class names) into a set of integer class IDs."""
    if not classes_arg:
        return None
    name_to_id = {n.lower(): i for i, n in enumerate(names or [])}
    selected: set[int] = set()
    for token in [t.strip() for t in classes_arg.split(",") if t.strip()]:
        if token.isdigit():
            selected.add(int(token))
        elif token.lower() in name_to_id:
            selected.add(name_to_id[token.lower()])
        else:
            sys.exit(f"Unknown class '{token}' in --classes (available: {names})")
    return selected if selected else None


def _looks_like_rtdetr(weights: str) -> bool:
    if "detr" in str(weights).lower():
        return True
    try:
        import torch

        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        if isinstance(ckpt, dict):
            model_obj = ckpt.get("model") or ckpt.get("ema")
            if model_obj is not None and "detr" in type(model_obj).__name__.lower():
                return True
            train_args = ckpt.get("train_args") or {}
            if isinstance(train_args, dict) and "detr" in str(train_args.get("model", "")).lower():
                return True
    except Exception:
        pass
    return False


def load_ultralytics_model(weights: str, model_type: str = "auto"):
    """Load an Ultralytics YOLO or RT-DETR model robustly."""
    try:
        from ultralytics import RTDETR, YOLO
    except ImportError:
        sys.exit("ultralytics is not installed: uv pip install ultralytics (or pass --pred-* folders)")

    mt = (model_type or "auto").lower()
    if mt == "rtdetr":
        return RTDETR(weights)
    if mt == "yolo":
        return YOLO(weights)

    prefer_rtdetr = _looks_like_rtdetr(weights)
    primary, secondary = (RTDETR, YOLO) if prefer_rtdetr else (YOLO, RTDETR)
    try:
        return primary(weights)
    except Exception:
        return secondary(weights)


def ultralytics_predict(
    weights: str,
    images: Iterable[Path],
    args,
    model_type: str = "auto",
) -> dict[Path, np.ndarray]:
    """Run batch inference with an Ultralytics checkpoint."""
    image_list = list(images)
    model = load_ultralytics_model(weights, model_type=model_type)
    out: dict[Path, np.ndarray] = {}
    bs = max(1, args.batch)
    for i in range(0, len(image_list), bs):
        chunk = image_list[i:i + bs]
        results = model.predict(
            [str(p) for p in chunk],
            conf=args.conf,
            iou=args.nms_iou,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
            max_det=args.max_det,
        )
        for p, r in zip(chunk, results):
            b = r.boxes
            if b is None or len(b) == 0:
                out[p] = np.zeros((0, 6), dtype=float)
                continue
            xyxy = b.xyxy.cpu().numpy()
            out[p] = np.concatenate(
                [b.cls.cpu().numpy()[:, None], xyxy, b.conf.cpu().numpy()[:, None]],
                axis=1,
            )
    return out


def folder_predict(
    pred_dir: Path,
    images: Iterable[Path],
    images_root: Path,
    sizes: dict[Path, tuple[int, int]],
    conf: float,
) -> dict[Path, np.ndarray]:
    """Load YOLO-format prediction txt files from a directory."""
    out: dict[Path, np.ndarray] = {}
    for p in images:
        rel = p.relative_to(images_root).with_suffix(".txt")
        cand = pred_dir / rel
        if not cand.is_file():
            cand = pred_dir / (p.stem + ".txt")
        arr = read_yolo_txt(cand, *sizes[p], with_conf=True)
        out[p] = arr[arr[:, 5] >= conf] if len(arr) else arr
    return out


def load_model_predictions(
    spec: ModelSpec,
    images: list[Path],
    images_root: Path,
    sizes: dict[Path, tuple[int, int]],
    args,
) -> dict[Path, np.ndarray]:
    """Load predictions for a ModelSpec from either a prediction directory or Ultralytics weights."""
    if spec.is_pred_dir:
        return folder_predict(Path(spec.path), images, images_root, sizes, args.conf)
    return ultralytics_predict(spec.path, images, args, model_type=spec.model_type)
