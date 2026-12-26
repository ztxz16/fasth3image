"""Compare warmed medians, exact output checksums and sampled peak GPU usage."""
import json
from pathlib import Path
from statistics import median
import sys


def results(name):
    lines = (Path(name)/"results.jsonl").read_text().splitlines()
    out = {}
    for line in lines:
        data = json.loads(line)
        if data["key"] in out:
            raise ValueError("Duplicate benchmark result")
        out[data["key"]] = data
    return out


def compare(old, new):
    if not old or set(old) != set(new):
        raise ValueError("Missing results")
    mismatches = [k for k in old if any(old[k][i] != new[k][i] for i in ["seed", "canvas", "sha256"])]
    for group in dict.fromkeys(k.split("-")[0] for k in old):
        keys = [k for k in old if k.startswith(group+"-") and not k.endswith("-0")]
        if not keys:
            raise ValueError("No warm samples")
        a, b = (median(d[k]["seconds"] for k in keys) for d in [old, new])
        print(f"{group:>8} n={len(keys)}  {a:.4f} s -> {b:.4f} s  time {(b/a-1)*100:+.2f}%")
    print("Sampled peak MiB per GPU", *[list(map(max, zip(*(d["peak_mib"] for d in s.values())))) for s in [old,new]])
    if mismatches:
        raise SystemExit("Check outputs: "+", ".join(mismatches))
    print(f"All {len(old)} PNG hashes, seeds and canvas sizes agree")


if __name__ == "__main__":
    compare(results(sys.argv[1]), results(sys.argv[2]))
