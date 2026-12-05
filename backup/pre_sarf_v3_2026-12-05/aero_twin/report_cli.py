"""Regenerate figures and report tables from saved evaluation results."""

import argparse
import json
from pathlib import Path

import pandas as pd

from .report import generate


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("aero_twin/run"))
    args = parser.parse_args()
    reports = args.output / "reports"
    generate(args.output, json.loads((reports / "metrics.json").read_text(encoding="utf-8")),
             pd.read_csv(reports / "split_manifest.csv"))


if __name__ == "__main__":
    main()
