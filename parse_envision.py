# /// script
# requires-python = ">=3.13"
# dependencies = [
#     "pandas"
# ]
# ///
"""
Parse EnVision "Plate2" export CSVs (one file per timepoint) into one tidy table.

Usage:
    python parse_envision.py file1.csv file2.csv ... -o combined.csv
    python parse_envision.py /path/to/folder -o combined.csv     # all *.csv in folder

Output: one row per well per timepoint, with columns
    timepoint, measured_at, elapsed_h, well, row, col, gfp_rfu, lum_cps, lum_xtalk
Empty wells are dropped.
"""
import argparse
import csv
import re
from datetime import datetime
from pathlib import Path

import pandas as pd

ROWS = "ABCDEFGHIJKLMNOP"


def classify(title: str):
    """Map a section title to an output column name."""
    t = title.lower()
    if t.startswith("calculated results") and "crosstalk" in t:
        return "lum_xtalk"
    if t.startswith("results for") and ("gfp" in t or "rfu" in t):
        return "gfp_rfu"
    if t.startswith("results for") and ("lum" in t or "cps" in t):
        return "lum_cps"
    if t.startswith("results for") or t.startswith("calculated results"):
        # unknown channel: keep it under a sanitized name
        return re.sub(r"\W+", "_", t).strip("_")[:40]
    return None


def parse_file(path: Path) -> pd.DataFrame:
    with open(path, newline="", encoding="utf-8-sig") as f:
        lines = list(csv.reader(f))

    data = {}          # (row, col) -> {channel: value}
    measured_at = None
    i = 0
    while i < len(lines):
        line = lines[i]
        first = line[0].strip() if line else ""

        # measurement date from the Plate information header/value pair
        if first == "Plate" and "Measurement date" in line and measured_at is None:
            idx = line.index("Measurement date")
            vals = lines[i + 1]
            if idx < len(vals) and vals[idx]:
                measured_at = datetime.strptime(vals[idx].strip(), "%m/%d/%Y %I:%M:%S %p")

        channel = classify(first) if first else None
        if channel and i + 1 < len(lines):
            header = lines[i + 1]
            cols = [int(c) for c in header[1:] if c.strip().isdigit()]
            for r in lines[i + 2:i + 2 + len(ROWS)]:
                if not r or r[0].strip() not in ROWS:
                    break
                for c, v in zip(cols, r[1:]):
                    v = v.strip()
                    if v and v not in ("-", "N/A"):
                        data.setdefault((r[0].strip(), c), {})[channel] = float(v)
            i += 2 + len(ROWS)
            continue
        i += 1

    df = pd.DataFrame(
        [{"row": r, "col": c, **vals} for (r, c), vals in data.items()]
    )
    df["timepoint"] = path.stem
    df["measured_at"] = measured_at
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+", help="CSV files or folders")
    ap.add_argument("-o", "--output", default="plate_timecourse.csv")
    args = ap.parse_args()

    files = []
    for p in map(Path, args.inputs):
        files += sorted(p.glob("*.csv")) if p.is_dir() else [p]

    df = pd.concat([parse_file(f) for f in files], ignore_index=True)

    df["measured_at"] = pd.to_datetime(df["measured_at"], errors="coerce")
    t0 = df["measured_at"].min()
    df["elapsed_h"] = (df["measured_at"] - t0).dt.total_seconds() / 3600
    df["well"] = df["row"] + df["col"].astype(str).str.zfill(2)
    df["row_idx"] = df["row"].map(ROWS.index)

    lead = ["timepoint", "measured_at", "elapsed_h", "well", "row", "col"]
    channels = [c for c in ["gfp_rfu", "lum_cps", "lum_xtalk"] if c in df] + \
               [c for c in df.columns if c not in lead + ["gfp_rfu", "lum_cps", "lum_xtalk", "row_idx"]]
    df = df.sort_values(["measured_at", "row_idx", "col"])[lead + channels]
    df["elapsed_h"] = df["elapsed_h"].round(3)
    df.to_csv(args.output, index=False)
    print(f"{len(files)} files -> {len(df)} rows -> {args.output}")


if __name__ == "__main__":
    main()
