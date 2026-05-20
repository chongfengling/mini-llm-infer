"""Export Hugging Face checkpoints into mini-llm-infer runtime artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="HF model id or local checkpoint path.")
    parser.add_argument("--out", required=True, type=Path, help="Output artifact directory.")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "weights").mkdir(exist_ok=True)

    metadata = {
        "source_model": args.model,
        "dtype": args.dtype,
        "format_version": 1,
        "status": "skeleton",
        "notes": [
            "Install transformers and safetensors to implement real checkpoint export.",
            "Weights should be converted offline; runtime should only load prepared artifacts.",
        ],
    }
    (args.out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Wrote skeleton metadata to {args.out / 'metadata.json'}")


if __name__ == "__main__":
    main()

