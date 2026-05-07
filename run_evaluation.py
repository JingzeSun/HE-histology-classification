"""Compatibility evaluation entry point.

``--type 0`` evaluates Jianhao's stagewise ResNet18 pipeline.
``--type 1`` evaluates the shared end-to-end pipeline.
All other arguments are forwarded unchanged.
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--type", type=int, choices=[0, 1], default=0)
    args, remaining = parser.parse_known_args()

    if args.type == 0:
        from pipeline.stagewise.e2e_test import main as stagewise_eval_main

        sys.argv = [sys.argv[0]] + remaining
        stagewise_eval_main()
        return

    from pipeline.e2e.run_evaluation import main as e2e_eval_main

    sys.argv = [sys.argv[0]] + remaining
    e2e_eval_main()


if __name__ == "__main__":
    main()
