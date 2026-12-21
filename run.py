"""Run the REFIT / UCI study from local files. No network calls or uploads."""

import argparse
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


def digest(file):
    h = sha256()
    with file.open("rb") as src:
        for chunk in iter(lambda: src.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--hourly", type=Path, help="Hourly REFIT CSV or private study backup ZIP"
    )
    g.add_argument(
        "--raw-dir", type=Path, help="Directory containing the 20 processed REFIT CSVs"
    )
    p.add_argument("--uci", type=Path, required=True, help="Original UCI ZIP")
    p.add_argument("--output", type=Path, default=Path("artifacts"))
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--threads",
        type=int,
        choices=(1, 2),
        default=2,
        help="Use 2 for reference results",
    )
    p.add_argument(
        "--resume", action="store_true", help="Reuse complete REFIT fits from this run"
    )
    args = p.parse_args()
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        p.error("Run Python with validation assertions enabled.")
    if args.workers <= 0:
        p.error("Provide a positive worker count.")
    if not args.uci.is_file():
        p.error("UCI archive is missing.")
    if args.output.exists() and any(args.output.iterdir()) and not args.resume:
        p.error("Choose an empty output directory or use --resume for the same data.")
    args.output.mkdir(exist_ok=True, parents=True)
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["OMP_NUM_THREADS"] = str(args.threads)
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

    def call(module, *parts):
        print("Running", module, flush=True)
        subprocess.run(
            [sys.executable, "-m", "loadstudy." + module, *map(str, parts)], check=True
        )

    hourly = args.hourly
    if args.raw_dir:
        hourly = args.output / "refit_hourly.csv"
        call("prepare", args.raw_dir, hourly)
    if not hourly.is_file():
        p.error("Hourly REFIT input is missing.")
    cache = args.output / "runs"
    summary = args.output / "summary"
    settings = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            lib: version(lib)
            for lib in (
                "lightgbm",
                "numpy",
                "pandas",
                "scikit-learn",
                "scipy",
                "matplotlib",
            )
        },
        "input_sha256": {"refit": digest(hourly), "uci": digest(args.uci)},
        "refit_point_scale_threads": args.threads,
        "seed": 42,
        "refit_quantile_threads": 1,
        "uci_threads": 1,
    }
    manifest = args.output / "run.json"
    if manifest.exists() and json.loads(manifest.read_text())["settings"] != settings:
        p.error("Inputs or runtime settings changed. Choose a fresh output directory.")
    stamp = dict(
        settings=settings,
        started_utc=datetime.now(timezone.utc).isoformat(),
        complete=False,
    )
    manifest.write_text(json.dumps(stamp, indent=2))
    call(
        "train",
        hourly,
        cache,
        "--workers",
        args.workers,
        "--threads",
        args.threads,
        *(["--resume"] if args.resume else []),
    )
    call("external", hourly, args.uci, cache / "external")
    call("evaluation", hourly, cache)
    call("compare", cache, summary)
    call("report", cache, summary)
    stamp.update(complete=True, completed_utc=datetime.now(timezone.utc).isoformat())
    manifest.write_text(json.dumps(stamp, indent=2))
    print("Reports saved to", summary)


if __name__ == "__main__":
    main()
