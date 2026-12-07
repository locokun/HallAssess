#!/usr/bin/env python3
"""Assess restoration hallucinations in a single image or a CSV image list."""
import argparse
import csv
import json
import os
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", default=os.environ.get("HALLASSESS_ASSETS"),
                        help="Directory obtained by extracting the data/checkpoint archives together")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", help="Single restored candidate image")
    group.add_argument("--manifest", help="CSV with image_path and optional input_path columns")
    parser.add_argument("--input-image", help="Corresponding input patch for a new single candidate")
    parser.add_argument("--output", required=True, help="JSONL output (one record per candidate)")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:0 (another CUDA index is allowed)")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--limit", type=int, help="Process at most this many rows")
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU thread count")
    args = parser.parse_args()
    if not args.assets:
        parser.error("--assets or HALLASSESS_ASSETS is required")
    if args.input_image and not args.image:
        parser.error("--input-image requires --image; use an input_path CSV column for batches")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.threads < 1 or args.max_new_tokens < 1:
        parser.error("--threads and --max-new-tokens must be positive")
    return args


def main():
    args = parse_args()
    root = Path(args.assets).expanduser().resolve()
    if args.manifest:
        with Path(args.manifest).open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if "image_path" not in (reader.fieldnames or []):
                raise ValueError("The CSV must contain image_path; relative image paths are asset-relative.")
            rows = list(reader)
    else:
        # CLI single-image paths follow the current working directory.
        rows = [{"image_path": str(Path(args.image).expanduser().resolve()),
                 "input_path": str(Path(args.input_image).expanduser().resolve()) if args.input_image else ""}]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No input rows")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"Output already exists; choose a new path: {output}")
    from hallassess.inputs import asset_path
    def resolve(value):
        return Path(value).expanduser().resolve() if Path(value).expanduser().is_absolute() else asset_path(root, value)
    for row in rows:
        if not row.get("image_path", "").strip():
            raise ValueError("Empty image_path in CSV")
        for key in ("image_path", "input_path"):
            if row.get(key) and not resolve(row[key]).is_file():
                raise FileNotFoundError(resolve(row[key]))
    import torch
    from hallassess import HallAssess
    torch.set_num_threads(args.threads)
    system = HallAssess(root, device=args.device, max_new_tokens=args.max_new_tokens)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse to silently replace an existing run.
    with output.open("x", encoding="utf-8") as handle:
        for index, row in enumerate(rows, 1):
            paired = resolve(row["input_path"]) if row.get("input_path") else None
            result = system.infer_image(resolve(row["image_path"]), paired)
            result["image_path"] = row["image_path"]
            if row.get("sample_id"):
                result["sample_id"] = row["sample_id"]
            # Annotation labels and domain metadata never enter the model.
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
            handle.flush()
            print(f"[{index}/{len(rows)}] {result['final_class_name']} "
                  f"score={result['hallucination_score']:.6f}", flush=True)


if __name__ == "__main__":
    main()
