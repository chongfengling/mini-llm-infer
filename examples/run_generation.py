"""Run greedy generation with mini-llm-infer artifacts.

This is a command-line placeholder for the future Python binding or subprocess
wrapper around the C++ runtime.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print("mini-llm-infer generation skeleton")
    print(f"model_dir={args.model_dir}")
    print(f"prompt={args.prompt!r}")
    print(f"max_new_tokens={args.max_new_tokens}")
    print("TODO: load tokenizer, call runtime prefill/decode, and print generated text.")


if __name__ == "__main__":
    main()

