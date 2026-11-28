import argparse
import csv
import json
import math
import sys
from pathlib import Path
from simulations.to_csv import flatten

ROOT = Path(__file__).resolve().parents[1]
NEW, OLD = ROOT / "output" / "csv", ROOT / "results"
TOL = 1e-9


def table(path):
    if path.suffix == ".json":
        return {k: str(v) for k, v in flatten(json.loads(path.read_text()))}
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    if rows[0] == ["quantity", "value"]:
        return {r[0]: r[1] for r in rows[1:]}
    if any(len(r) != len(rows[0]) for r in rows[1:]):
        raise ValueError(f"Ragged CSV: {path}")
    result = {(i, c): v for i, r in enumerate(rows[1:]) for c, v in zip(rows[0], r)}
    result["__columns__"] = repr(rows[0])
    result["__rows__"] = str(len(rows)-1)
    return result


def close(a, b):
    if a == b:
        return True
    try:
        x, y = float(a), float(b)
    except ValueError:
        return False
    if not math.isfinite(x) or not math.isfinite(y):
        return (math.isnan(x) and math.isnan(y)) or x == y
    return abs(x - y) <= TOL * max(1.0, abs(x), abs(y))


def main():
    parser = argparse.ArgumentParser(description="Compare regenerated results with retained reference outputs.")
    parser.add_argument("--allow-missing", action="store_true", help="Permit a partial rerun; missing outputs are still listed.")
    args = parser.parse_args()
    bad, missing, matched = 0, 0, 0
    pairs = [(old, NEW / old.name) for old in sorted(OLD.glob("*.csv"))]
    for original, generated in [("sensitivity", "additional_sensitivity"), ("practical", "practical"), ("calibration", "calibration"), ("kmrp", "kmrp")]:
        for old in sorted((ROOT / "results_additional" / original).iterdir()):
            if old.suffix in (".csv", ".json"):
                pairs.append((old, ROOT / "output" / generated / old.name))
    for old, new in pairs:
        label = str(old.relative_to(ROOT))
        if not new.exists():
            print(f"{label}: not rerun")
            missing += 1
            continue
        a, b = table(new), table(old)
        diff = [k for k in b if k not in a or not close(a[k], b[k])]
        diff.extend(k for k in a if k not in b)
        print(f"{label}: {'matches' if not diff else f'{len(diff)} values differ, e.g. {diff[0]}'}")
        bad += bool(diff)
        matched += not diff
    print(f"Matched: {matched}; differing: {bad}; not rerun: {missing}")
    sys.exit(1 if bad or (missing and not args.allow_missing) else 0)


if __name__ == "__main__":
    main()
