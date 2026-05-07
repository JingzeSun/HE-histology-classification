"""Compatibility training entry point.

Older project notes used:

    python run_train.py --type 0   # stagewise
    python run_train.py --type 1   # end-to-end

The main branch now stores those implementations under ``pipeline/stagewise``
and ``pipeline/e2e``.  This wrapper preserves the old interface while forwarding
all remaining CLI arguments to the selected pipeline.
"""
from __future__ import annotations

import argparse
import sys


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--type", type=int, choices=[0, 1], default=0)
    args, remaining = parser.parse_known_args()

    if args.type == 0:
        from pipeline.stagewise.train import main as stagewise_main

        sys.argv = [sys.argv[0]] + remaining
        stagewise_main()
        return

    from pipeline.e2e.run_train import main as e2e_main

    sys.argv = [sys.argv[0]] + remaining
    e2e_main()


if __name__ == "__main__":
    main()
