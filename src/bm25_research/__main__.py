import argparse
import os
import sys
import traceback
from pathlib import Path
from time import time_ns


def main(argv=None):
    # Set before importing NumPy or libraries that may load a BLAS backend.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
        os.environ[var] = "1"
    from . import datasets, experiments, preparation, visualization
    from .util import GIB, MemoryBudget, write_json

    parser = argparse.ArgumentParser(description="MIRACL Russian lexical retrieval research")
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--max-ram-gib", type=float, default=8.)
    parser.add_argument("--reserve-gib", type=float, default=1.)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor")
    download = commands.add_parser("download")
    download.add_argument("--annotations-only", action="store_true")
    download.add_argument("--dataset", choices=("miracl", "ria"), default="miracl")
    for command in ("prepare", "tune", "benchmark", "plot", "report"):
        sub = commands.add_parser(command)
        sub.add_argument("--profile", default="pilot", choices=("smoke", "pilot", "full"))
        if command == "prepare":
            sub.add_argument("--dataset", choices=("miracl", "ria"), default="miracl")
        if command == "benchmark":
            group = sub.add_mutually_exclusive_group()
            group.add_argument("--resume", action="store_true", help="Reuse successful configurations (default)")
            group.add_argument("--rerun", action="store_true", help="Write a separate run")
    opts = parser.parse_args(argv)
    if not (0 < opts.max_ram_gib <= 10 and 0 < opts.reserve_gib <= 10):
        parser.error("Expect 0 < RAM limit and reserve <= 10 GiB")
    root = opts.root.resolve()
    if not (root / "configs" / "profiles.toml").is_file():
        parser.error(f"Cannot find configs/profiles.toml under {root}")
    raw = root / "data" / "raw" / "miracl-ru"
    budget = MemoryBudget(int(opts.max_ram_gib * GIB), int(opts.reserve_gib * GIB))
    try:
        if opts.command == "doctor":
            import json

            print(json.dumps(experiments.environment(root), indent=2))
            budget.check()
        elif opts.command == "download":
            if opts.dataset == "ria":
                from .adapters import ria

                if opts.annotations_only:
                    parser.error("--annotations-only is available only for MIRACL")
                ria.download(root / "data/raw/ria")
            else:
                datasets.download(raw, opts.annotations_only)
        elif opts.command == "prepare":
            if opts.dataset == "ria":
                from .adapters import ria

                print(ria.prepare(root / "data/raw/ria", root / "data/processed/ria", budget.check))
            else:
                print(preparation.prepare(root, raw, opts.profile, budget))
        elif opts.command == "tune":
            if opts.profile == "full":
                parser.error("Tune on pilot; full reuses the frozen pilot configuration")
            folder, subset = preparation.prepare(root, raw, opts.profile, budget)
            print(experiments.tune(root, folder, subset, budget)["params"])
        elif opts.command == "benchmark":
            print(experiments.benchmark(root, opts.profile, budget, opts.rerun))
            print(visualization.publish(root, opts.profile))
        else:
            print(visualization.publish(root, opts.profile, opts.command == "plot", opts.command == "report"))
    except (Exception, KeyboardInterrupt) as error:
        path = root / "results" / "errors" / f"{time_ns()}-{opts.command}.json"
        write_json(path, {"arguments": vars(opts) | {"root": str(root)}, "status": "failed",
                          "error": repr(error), "traceback": traceback.format_exc()})
        print(f"{error}\nDetails: {path}", file=sys.stderr)
        return 130 if isinstance(error, KeyboardInterrupt) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
