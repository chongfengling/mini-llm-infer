"""End-to-end model benchmark entry point."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prompt-len", type=int, default=512)
    parser.add_argument("--generate-len", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("model benchmark skeleton")
    print(vars(args))
    print("TODO: measure TTFT, prefill tokens/s, decode tokens/s, and peak GPU memory.")


if __name__ == "__main__":
    main()

