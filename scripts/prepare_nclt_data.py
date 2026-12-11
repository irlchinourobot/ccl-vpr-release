#!/usr/bin/env python3
import argparse
import csv
import os
from pathlib import Path
import numpy as np
import torch


def load_label_map(class_csv: Path) -> dict[str, int]:
    label_map: dict[str, int] = {}
    with class_csv.open("r", encoding="utf-8", errors="replace") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                key = row[0].strip()
                val = int(float(row[1].strip()))
                if key:
                    label_map[key] = val
    return label_map


def main() -> None:
    p = argparse.ArgumentParser(description="Convert NCLT feature CSVs and class labels to .pt tensors.")
    p.add_argument("--feature_dir", type=Path, nargs="+", required=True, help="One or more directories containing per-timestamp feature .csv files")
    p.add_argument("--class_csv", type=Path, nargs="+", required=True, help="One or more CSVs mapping timestamp to class label")
    p.add_argument("--out_x", type=Path, required=True, help="Output path for feature tensor (.pt)")
    p.add_argument("--out_y", type=Path, required=True, help="Output path for label tensor (.pt)")
    p.add_argument("--max_samples", type=int, default=None, help="Optional limit across all processed files")
    args = p.parse_args()

    label_map: dict[str, int] = {}
    for c_path in args.class_csv:
        label_map.update(load_label_map(c_path))

    xs, ys = [], []
    for f_dir in args.feature_dir:
        for entry in os.scandir(f_dir):
            if not entry.is_file() or not entry.name.endswith(".csv"):
                continue
            stem = entry.name[:-4]
            if stem not in label_map:
                continue
            with open(entry.path, "r", encoding="utf-8", errors="replace") as fp:
                vec = np.fromstring(fp.read(), sep=",", dtype=np.float32)
            if vec.size == 0:
                continue
            xs.append(vec)
            ys.append(label_map[stem])
            if args.max_samples is not None and len(xs) >= args.max_samples:
                break
        if args.max_samples is not None and len(xs) >= args.max_samples:
            break

    if not xs:
        raise RuntimeError("No matching feature/label samples found.")

    x_tensor = torch.tensor(np.stack(xs), dtype=torch.float32)
    y_tensor = torch.tensor(ys, dtype=torch.long)
    args.out_x.parent.mkdir(parents=True, exist_ok=True)
    args.out_y.parent.mkdir(parents=True, exist_ok=True)
    torch.save(x_tensor, args.out_x)
    torch.save(y_tensor, args.out_y)
    print(f"Saved X={tuple(x_tensor.shape)}, Y={tuple(y_tensor.shape)}, num_classes={int(y_tensor.max().item()) + 1}")


if __name__ == "__main__":
    main()
