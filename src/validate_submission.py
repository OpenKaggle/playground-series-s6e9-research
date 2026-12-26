#!/usr/bin/env python3
"""Fail closed when a Playground S6E9 submission violates the official schema."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "Will_Buy_EV"
ID_COL = "id"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_submission(path: Path) -> pd.DataFrame:
    # pandas.read_csv can silently turn an extra leading field into the index.
    # Check CSV record width before tabular interpretation; IDs are labels, not numbers.
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.reader(stream, strict=True)
        if next(rows, None) != [ID_COL, TARGET]:
            raise ValueError(f"expected header: {ID_COL},{TARGET}")

        def checked_rows():
            for row in rows:
                if len(row) != 2:
                    raise ValueError(f"line {rows.line_num}: expected 2 fields; found {len(row)}")
                yield row

        return pd.DataFrame.from_records(checked_rows(), columns=[ID_COL, TARGET])


def finite_or_none(value: float) -> float | None:
    return float(value) if math.isfinite(value) else None


def validate(sample_path: Path, candidate_path: Path) -> dict:
    report = {"candidate": str(candidate_path), "sha256": sha256(candidate_path)}
    frames = {}
    for label, path in (("sample", sample_path), ("candidate", candidate_path)):
        try:
            frames[label] = read_submission(path)
        except (ValueError, csv.Error) as exc:
            return {**report, "checks": {f"{label}_csv_schema": False},
                    "error": str(exc), "all_checks_pass": False}
    sample, candidate = frames["sample"], frames["candidate"]
    ids = candidate[ID_COL]
    values = pd.to_numeric(candidate[TARGET], errors="coerce")
    checks = {
        "columns_exact": True,  # Both headers and all record widths were checked above.
        "row_count_exact": len(candidate) == len(sample),
        "ids_unique": bool(ids.is_unique),
        "ids_present": bool(ids.str.strip().ne("").all()),
        "ids_match_sample_in_order": ids.equals(sample[ID_COL]),
        "predictions_numeric": not bool(values.isna().any()),
        "predictions_finite": bool(np.isfinite(values).all()),
        "predictions_in_unit_interval": bool(values.between(0.0, 1.0).all()),
        "predictions_nonconstant": int(values.nunique()) > 1,
    }
    finite = bool(np.isfinite(values).all()) and bool(len(values))
    return {
        **report,
        "rows": len(candidate),
        "prediction_min": finite_or_none(values.min()) if finite else None,
        "prediction_max": finite_or_none(values.max()) if finite else None,
        "prediction_mean": finite_or_none(values.mean()) if finite else None,
        "prediction_std": finite_or_none(values.std()) if finite else None,
        "checks": checks,
        "all_checks_pass": all(checks.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.sample, args.candidate)
    rendered = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    print(rendered, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    if not report["all_checks_pass"]:
        raise SystemExit("Submission validation failed")


if __name__ == "__main__":
    main()
