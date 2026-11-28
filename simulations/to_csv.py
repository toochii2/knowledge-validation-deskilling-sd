import csv
import gzip
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[1] / "output"
CSV = RES / "csv"


def flatten(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from flatten(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, list) and obj and all(isinstance(v, (int, float)) or v is None for v in obj):
        for i, v in enumerate(obj):
            yield f"{prefix}[{i}]", v
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from flatten(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def summary(path):
    rows = list(flatten(json.loads(path.read_text())))
    with open(CSV / f"{path.stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["quantity", "value"])
        w.writerows(rows)


def runs(path):
    # Load each compressed array once, rather than decompressing it for every row.
    with np.load(path) as z:
        cols = sorted(z.files)
        arrays = [z[c] for c in cols]
    with open(CSV / f"runs_{path.stem}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["run"] + cols)
        for i, row in enumerate(zip(*arrays)):
            w.writerow([i] + [repr(float(x)) for x in row])


def main():
    CSV.mkdir(parents=True, exist_ok=True)
    for p in sorted(RES.glob("*.json")):
        summary(p)
    for p in sorted((RES / "runs").glob("mc_*.npz")):
        runs(p)
    for p in sorted(RES.glob("*.csv.gz")):
        (CSV / p.name[:-3]).write_bytes(gzip.decompress(p.read_bytes()))
    for p in sorted(RES.glob("*.csv")):
        (CSV / p.name).write_bytes(p.read_bytes())


if __name__ == "__main__":
    main()
