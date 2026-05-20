"""Operator-level benchmark entry point."""

from __future__ import annotations

import argparse


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", required=True, choices=["quant_linear", "rms_norm", "rope", "attention"])
    parser.add_argument("--dtype", default="fp16")
    parser.add_argument("--m", type=int, default=1)
    parser.add_argument("--n", type=int, default=2048)
    parser.add_argument("--k", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--iters", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("operator benchmark skeleton")
    print(vars(args))
    print("TODO: call C++/CUDA runtime and report latency, bandwidth, and effective throughput.")


if __name__ == "__main__":
    main()

