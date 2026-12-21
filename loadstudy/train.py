"""Generate all REFIT predictions. Each saved result is local to one design and one fold."""

import argparse
import hashlib
import time
from pathlib import Path

import numpy as np

from .data import HORIZONS, load_refit, split
from .fit import fit_predict


def initialize(path, output, threads):
    global DATA, CUTS, OUTPUT, THREADS
    THREADS = threads
    _, _, DATA, CUTS = load_refit(path)
    OUTPUT = Path(output)
    assert len(DATA) == 20 and sum(map(len, DATA.values())) == 197467


def train_one(job):
    home, k, purge = job
    tag = "purged" if purge else "original"
    target = OUTPUT / tag / f"H{k}_HH{home}.npz"
    start = time.monotonic()
    inputs = split(DATA, CUTS, home, k, purge)
    d = fit_predict(*inputs, k, threads=THREADS)
    temp = target.with_suffix(".temp.npz")
    np.savez_compressed(temp, **d)
    temp.replace(target)
    return f"{tag} H{k} HH{home} {time.monotonic() - start:.1f}s"


def main():
    from concurrent.futures import ProcessPoolExecutor

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("hourly", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument(
        "--threads",
        type=int,
        choices=[1, 2],
        default=2,
        help="Threads for point and scale only",
    )
    p.add_argument("--design", choices=["both", "original", "purged"], default="both")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    signature = hashlib.sha256(str(args.threads).encode())
    for file in [
        args.hourly,
        Path(__file__),
        Path(__file__).with_name("fit.py"),
        Path(__file__).with_name("data.py"),
    ]:
        with file.open("rb") as f:
            for chunk in iter(lambda: f.read(2**20), b""):
                signature.update(chunk)
    record = args.output / "input_and_training.sha256"
    if record.exists() and record.read_text() != signature.hexdigest():
        raise ValueError(
            "Input or training scripts changed. Choose a fresh output directory."
        )
    record.write_text(signature.hexdigest())
    homes = list(range(1, 14)) + list(range(15, 22))
    jobs = []
    for tag in ("purged", "original"):
        if args.design not in ("both", tag):
            continue
        (args.output / tag).mkdir(exist_ok=True)
        for k in HORIZONS:
            for h in homes:
                path = args.output / tag / f"H{k}_HH{h}.npz"
                if args.resume and path.is_file():
                    continue
                jobs.append((h, k, tag == "purged"))
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=initialize,
        initargs=(args.hourly, args.output, args.threads),
    ) as pool:
        for i, msg in enumerate(pool.map(train_one, jobs), 1):
            print(i, "/", len(jobs), msg, flush=True)


if __name__ == "__main__":
    main()
