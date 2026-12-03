"""Generate responses for one safety benchmark using its native settings."""

from __future__ import annotations

import argparse
import runpy
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
COMMON_BENCHMARKS = ("harmbench", "jbb", "wjb")
SPECIALIZED_SCRIPTS = {
    "dija": SCRIPT_DIR / "generation" / "evaluate_dija_advbench_generation.py",
    "pad": SCRIPT_DIR / "generation" / "evaluate_pad_generation.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        add_help=False,
        allow_abbrev=False,
    )
    parser.add_argument(
        "--benchmark",
        choices=sorted((*COMMON_BENCHMARKS, *SPECIALIZED_SCRIPTS)),
        required=True,
        help="Run exactly one benchmark. Mixed benchmark runs are unsupported.",
    )
    parser.add_argument("--backbone", choices=("llada", "dream"), default="llada")
    if sys.argv[1:] in (["--help"], ["-h"]):
        parser.print_help()
        return
    args, forwarded = parser.parse_known_args()
    sys.argv[1:] = forwarded
    if args.backbone == "dream":
        sys.path.insert(0, str(SCRIPT_DIR.parents[1]))
        from scripts.evaluation.generation.evaluate_dream_generation import generate

        generate(args.benchmark)
    elif args.benchmark in COMMON_BENCHMARKS:
        sys.path.insert(0, str(SCRIPT_DIR.parents[1]))
        from scripts.evaluation.generation._evaluate_safety_common import main as generate

        generate(args.benchmark)
    else:
        runpy.run_path(str(SPECIALIZED_SCRIPTS[args.benchmark]), run_name="__main__")


if __name__ == "__main__":
    main()
