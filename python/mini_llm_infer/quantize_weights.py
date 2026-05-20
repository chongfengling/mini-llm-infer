"""Quantize exported weights into INT8/INT4 weight-only artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="FP16 artifact directory.")
    parser.add_argument("--out", required=True, type=Path, help="Quantized artifact directory.")
    parser.add_argument("--dtype", required=True, choices=["int8", "int4"])
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--symmetric", action="store_true", default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "weights").mkdir(exist_ok=True)

    metadata = {
        "source_artifact": str(args.input),
        "weight_dtype": args.dtype,
        "group_size": args.group_size,
        "symmetric": args.symmetric,
        "format_version": 1,
        "status": "skeleton",
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote skeleton quant metadata to {args.out / 'metadata.json'}")


if __name__ == "__main__":
    main()

