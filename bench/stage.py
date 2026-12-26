"""Optional one-time model staging for slow disks. Requires a new destination.
This utility is separate from inference. It never modifies or evicts the source.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os
import shutil
import tempfile
import time


def stage(src, dst, workers):
    if not (src / "pdd_fused_heads.safetensors").is_file():
        raise ValueError("Select the original MiniMax-H3-Image directory")
    if dst.exists() or src == dst or src in dst.parents:
        raise ValueError("Provide a new directory outside the checkpoint")
    if not 1 <= workers <= 32:
        raise ValueError("Choose 1..32 workers")
    weights = [x for x in src.rglob("*") if x.is_file() and
               all(not part.startswith(".") for part in x.relative_to(src).parts)]
    total = sum(x.stat().st_size for x in weights)
    if shutil.disk_usage(dst.parent).free < total + (1 << 30):
        raise OSError("Insufficient space for the checkpoint and 1 GiB margin")
    work = Path(tempfile.mkdtemp(dir=dst.parent, prefix=".h3-stage-"))
    start = time.monotonic()

    def copy(source):
        path = work / source.relative_to(src)
        path.parent.mkdir(parents=True, exist_ok=True)
        with source.open("rb") as fin, path.open("xb") as fout:
            before = os.fstat(fin.fileno())
            shutil.copyfileobj(fin, fout, 2 << 20)
            if fout.tell() != before.st_size or os.fstat(fin.fileno()).st_mtime_ns != before.st_mtime_ns:
                raise OSError(f"Checkpoint changed while staging {source.name}")
        return before.st_size

    try:
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for n in pool.map(copy, sorted(weights)):
                done += n
                if n > 100_000_000:
                    print(f"{done/total:.0%} staged", flush=True)
        if dst.exists():
            raise FileExistsError(dst)
        work.rename(dst)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    print(f"{total/1e9:.2f} GB in {time.monotonic()-start:.1f}s at {dst}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()
    stage(a.source.resolve(), a.destination.resolve(), a.workers)
