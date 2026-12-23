"""Seal the objective-wise random-data capacity summary from recorded plateau decisions."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.infosd.capacity_scaling.scaling_law import summarize_supply_measurement
from src.infosd.core.io import write_json_with_sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supply-dir", type=Path, default=Path("results/supply_measurement"))
    root = parser.parse_args().supply_dir
    write_json_with_sha256(root / "summary.json", summarize_supply_measurement(root))


if __name__ == "__main__":
    main()
