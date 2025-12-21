"""
Face alignment preprocessor for RAF-DB (or similar datasets).

Detects faces with MTCNN, crops with margin, and writes aligned images
to a parallel directory structure.

Usage:
  python -m src.data.preprocess_align_faces --input-dir src/data/rafdb 
      --output-dir src/data/rafdb_aligned --img-size 224 --margin 0.2
"""

import os
import argparse
from pathlib import Path

import cv2
import numpy as np
from mtcnn import MTCNN


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def crop_with_margin(img, box, margin_ratio=0.2):
    x, y, w, h = box
    cx = x + w / 2
    cy = y + h / 2
    m = int(max(w, h) * (1 + margin_ratio))
    x1 = int(cx - m / 2)
    y1 = int(cy - m / 2)
    x2 = int(cx + m / 2)
    y2 = int(cy + m / 2)
    h_img, w_img = img.shape[:2]
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(w_img, x2)
    y2 = min(h_img, y2)
    return img[y1:y2, x1:x2]


def align_directory(input_dir: Path, output_dir: Path, img_size: int = 224, margin: float = 0.2):
    detector = MTCNN()
    classes = [d for d in input_dir.iterdir() if d.is_dir()]
    for cls_dir in classes:
        out_cls = output_dir / cls_dir.name
        ensure_dir(out_cls)
        images = [p for p in cls_dir.iterdir() if p.is_file()]
        for img_path in images:
            try:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                detections = detector.detect_faces(rgb)
                if detections:
                    # Pick largest face
                    det = max(detections, key=lambda d: d['box'][2] * d['box'][3])
                    face = crop_with_margin(img, det['box'], margin_ratio=margin)
                else:
                    face = img
                face = cv2.resize(face, (img_size, img_size), interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(str(out_cls / img_path.name), face)
            except Exception:
                # Skip problematic files
                continue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input-dir', required=True, help='Input dataset dir with train/test subfolders')
    ap.add_argument('--output-dir', required=True, help='Output aligned dataset dir')
    ap.add_argument('--img-size', type=int, default=224)
    ap.add_argument('--margin', type=float, default=0.2)
    args = ap.parse_args()

    input_root = Path(args.input_dir)
    output_root = Path(args.output_dir)
    for split in ['train', 'test']:
        in_dir = input_root / split
        out_dir = output_root / split
        ensure_dir(out_dir)
        align_directory(in_dir, out_dir, img_size=args.img_size, margin=args.margin)


if __name__ == '__main__':
    main()
