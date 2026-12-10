"""YOLO left/right hand detector dataset creation, training, and inference."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from tqdm.auto import tqdm

from .data import read_jsonl, write_jsonl


def _ultralytics():
    try:
        from ultralytics import settings

        settings.update({"wandb": False})
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "YOLO commands require ultralytics; install with: pip install '.[yolo]'"
        ) from exc
    return YOLO


def _xyxy_to_yolo(
    box: list[float], width: int, height: int
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    return (
        (x0 + x1) / 2.0 / width,
        (y0 + y1) / 2.0 / height,
        (x1 - x0) / width,
        (y1 - y0) / height,
    )


def make_yolo_dataset(
    frames_dir: str | Path,
    boxes: str | Path,
    out_dir: str | Path,
    *,
    val_subjects: list[str],
    exclude_subjects: list[str] | None = None,
    limit: int | None = None,
) -> Path:
    """Create an Ultralytics YOLO dataset from extracted RGB images and hand boxes."""
    from PIL import Image

    frames_dir, boxes, out_dir = Path(frames_dir), Path(boxes), Path(out_dir)
    val_subject_set = set(val_subjects)
    exclude_subject_set = set(exclude_subjects or [])
    overlap = val_subject_set & exclude_subject_set
    if overlap:
        raise ValueError(
            f"Subjects cannot be both validation and excluded: {sorted(overlap)}"
        )

    box_rows = {row["sample_id"]: row for row in read_jsonl(boxes)}
    index_rows = [
        row
        for row in read_jsonl(frames_dir / "index.jsonl")
        if row.get("view") == "headset0"
    ]
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    train_list: list[str] = []
    val_list: list[str] = []
    input_subjects: set[str] = set()
    train_subjects: set[str] = set()
    actual_val_subjects: set[str] = set()
    for row in tqdm(index_rows, desc="YOLO dataset", unit="frame", dynamic_ncols=True):
        subject_id = str(row["subject_id"])
        input_subjects.add(subject_id)
        if subject_id in exclude_subject_set:
            continue
        box_row = box_rows.get(row["sample_id"], {})
        boxes_here = [
            box for box in (box_row.get("left_box"), box_row.get("right_box")) if box is not None
        ]
        if not boxes_here:
            continue
        source = frames_dir / row["image"]
        if not source.exists():
            continue
        split = "val" if subject_id in val_subject_set else "train"
        safe_name = (
            f"{row['subject_id']}__{row['scene_id']}__{int(row['frame_index']):06d}{source.suffix}"
        )
        image_path = out_dir / "images" / split / safe_name
        label_path = out_dir / "labels" / split / f"{Path(safe_name).stem}.txt"
        if not image_path.exists():
            try:
                os.symlink(source.resolve(), image_path)
            except FileExistsError:
                pass
            except OSError:
                shutil.copy2(source, image_path)
        with Image.open(source) as image:
            width, height = image.size
        lines = []
        for class_id, key in enumerate(("left_box", "right_box")):
            box = box_row.get(key)
            if box is None:
                continue
            cx, cy, bw, bh = _xyxy_to_yolo(list(map(float, box)), width, height)
            lines.append(f"{class_id} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}")
        label_path.write_text("\n".join(lines) + "\n")
        image_list_path = image_path.absolute()
        (val_list if split == "val" else train_list).append(str(image_list_path))
        (actual_val_subjects if split == "val" else train_subjects).add(subject_id)
        if limit is not None and len(train_list) + len(val_list) >= limit:
            break

    (out_dir / "train.txt").write_text("\n".join(train_list) + "\n")
    (out_dir / "val.txt").write_text("\n".join(val_list) + "\n")
    yaml_path = out_dir / "hand.yaml"
    val_entry = "val.txt" if val_list else "train.txt"
    yaml_path.write_text(
        f"path: {out_dir.resolve()}\n"
        f"train: train.txt\nval: {val_entry}\n"
        "names:\n  0: left_hand\n  1: right_hand\n"
    )
    provenance = {
        "schema_version": 1,
        "kind": "yolo_dataset",
        "frames_dir": str(frames_dir.resolve()),
        "boxes_source": str(boxes.resolve()),
        "input_subjects": sorted(input_subjects),
        "train_subjects": sorted(train_subjects),
        "val_subjects": sorted(actual_val_subjects),
        "excluded_subjects": sorted(exclude_subject_set),
        "train_images": len(train_list),
        "val_images": len(val_list),
        "limit": limit,
    }
    (out_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"YOLO dataset: {len(train_list)} train, {len(val_list)} val -> {yaml_path}")
    return yaml_path


def train_yolo(args: argparse.Namespace) -> None:
    YOLO = _ultralytics()
    model = YOLO(args.model)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
    )
    dataset_provenance_path = args.data.parent / "provenance.json"
    dataset_provenance = (
        json.loads(dataset_provenance_path.read_text())
        if dataset_provenance_path.exists()
        else {}
    )
    run_dir = args.project / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    provenance = {
        "schema_version": 1,
        "kind": "yolo_training",
        "data": str(args.data.resolve()),
        "initial_model": str(args.model),
        "epochs": args.epochs,
        "image_size": args.imgsz,
        "batch_size": args.batch,
        "train_subjects": dataset_provenance.get("train_subjects", []),
        "val_subjects": dataset_provenance.get("val_subjects", []),
        "excluded_subjects": dataset_provenance.get("excluded_subjects", []),
        "dataset_provenance": str(dataset_provenance_path.resolve()),
        "fixed_checkpoint": str((run_dir / "weights" / "last.pt").resolve()),
    }
    (run_dir / "training_provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )


def predict_yolo(args: argparse.Namespace) -> None:
    YOLO = _ultralytics()
    model = YOLO(args.model)
    rows = [
        row
        for row in read_jsonl(Path(args.frames_dir) / "index.jsonl")
        if row.get("view") == "headset0"
    ]
    if args.limit is not None:
        rows = rows[: args.limit]
    output: list[dict[str, Any]] = []
    for row in rows:
        image_path = Path(args.frames_dir) / row["image"]
        result = model.predict(
            source=str(image_path),
            conf=args.conf,
            iou=args.iou,
            verbose=False,
            device=args.device,
        )[0]
        best: dict[int, tuple[float, list[float]]] = {}
        if result.boxes is not None:
            for xyxy, cls, conf in zip(
                result.boxes.xyxy.tolist(),
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
            ):
                class_id = int(cls)
                if class_id in (0, 1) and float(conf) > best.get(class_id, (-1.0, []))[0]:
                    best[class_id] = (float(conf), [float(x) for x in xyxy])
        item: dict[str, Any] = {"sample_id": row["sample_id"]}
        for class_id, key in enumerate(("left_box", "right_box")):
            if class_id in best:
                item[key] = best[class_id][1]
                item[f"{key}_confidence"] = best[class_id][0]
        output.append(item)
        if len(output) % 500 == 0:
            print(f"detected {len(output)}/{len(rows)} frames", flush=True)
    write_jsonl(args.out, output)

    detector_provenance = (
        json.loads(args.detector_provenance.read_text())
        if args.detector_provenance is not None
        else {}
    )
    provenance_out = args.provenance_out or args.out.with_suffix(".provenance.json")
    provenance = {
        "schema_version": 1,
        "kind": "yolo_predictions",
        "frames_dir": str(args.frames_dir.resolve()),
        "model": str(Path(args.model).resolve()),
        "output": str(args.out.resolve()),
        "num_predictions": len(output),
        "detector_train_subjects": detector_provenance.get("train_subjects", []),
        "detector_val_subjects": detector_provenance.get("val_subjects", []),
        "excluded_subjects": detector_provenance.get("excluded_subjects", []),
        "detector_provenance": (
            None
            if args.detector_provenance is None
            else str(args.detector_provenance.resolve())
        ),
    }
    provenance_out.parent.mkdir(parents=True, exist_ok=True)
    provenance_out.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"Wrote detector boxes -> {args.out}")
    print(f"Wrote detector provenance -> {provenance_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLO hand detector utilities")
    sub = parser.add_subparsers(dest="cmd", required=True)

    make = sub.add_parser("make-dataset", help="Build an Ultralytics hand dataset")
    make.add_argument("--frames-dir", type=Path, required=True)
    make.add_argument("--boxes", type=Path, required=True)
    make.add_argument("--out", type=Path, required=True)
    make.add_argument("--val-subjects", nargs="*", default=["XYZ109", "LYA722"])
    make.add_argument("--exclude-subjects", nargs="*", default=[])
    make.add_argument("--limit", type=int, default=None)

    train_cmd = sub.add_parser("train", help="Train a YOLOv8 left/right hand detector")
    train_cmd.add_argument("--data", type=Path, required=True)
    train_cmd.add_argument("--model", default="yolov8n.pt")
    train_cmd.add_argument("--epochs", type=int, default=50)
    train_cmd.add_argument("--imgsz", type=int, default=640)
    train_cmd.add_argument("--batch", type=int, default=32)
    train_cmd.add_argument("--device", default="0")
    train_cmd.add_argument("--workers", type=int, default=8)
    train_cmd.add_argument("--project", type=Path, default=Path("runs/hand_detector"))
    train_cmd.add_argument("--name", default="show3d")

    predict_cmd = sub.add_parser("predict", help="Predict left/right hand boxes JSONL")
    predict_cmd.add_argument("--frames-dir", type=Path, required=True)
    predict_cmd.add_argument("--model", required=True)
    predict_cmd.add_argument("--out", type=Path, required=True)
    predict_cmd.add_argument("--conf", type=float, default=0.05)
    predict_cmd.add_argument("--iou", type=float, default=0.7)
    predict_cmd.add_argument("--device", default="0")
    predict_cmd.add_argument("--limit", type=int, default=None)
    predict_cmd.add_argument("--detector-provenance", type=Path, default=None)
    predict_cmd.add_argument("--provenance-out", type=Path, default=None)

    args = parser.parse_args()
    if args.cmd == "make-dataset":
        if args.limit is not None and args.limit < 1:
            make.error("--limit must be positive")
        make_yolo_dataset(
            args.frames_dir,
            args.boxes,
            args.out,
            val_subjects=args.val_subjects,
            exclude_subjects=args.exclude_subjects,
            limit=args.limit,
        )
    elif args.cmd == "train":
        train_yolo(args)
    else:
        if args.limit is not None and args.limit < 1:
            predict_cmd.error("--limit must be positive")
        predict_yolo(args)


if __name__ == "__main__":
    main()
