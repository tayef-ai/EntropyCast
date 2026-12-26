"""Download the BCCC-CIC-IDS2017 flow release and verify required metadata columns.

Requires the optional ``kagglehub`` package (public datasets download without
Kaggle credentials).  The dataset is ~375 MB compressed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

REQUIRED_COLUMNS = ("timestamp", "src_ip", "src_port", "dst_ip", "dst_port", "label")
REQUIRED_FILES = (
    "friday_benign.csv", "ddos_loit.csv",
    "monday_benign.csv", "wednesday_benign.csv",
    "dos_slowloris.csv", "dos_slowhttptest.csv", "dos_hulk.csv", "dos_golden_eye.csv",
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="bcccdatasets/network-intrusion-detection")
    args = parser.parse_args()

    import pandas as pd
    import kagglehub

    root = Path(kagglehub.dataset_download(args.dataset))
    print(f"Dataset root: {root}")
    for name in REQUIRED_FILES:
        matches = list(root.rglob(name))
        if not matches:
            raise FileNotFoundError(f"Required file not found: {name}")
        path = matches[0]
        header = pd.read_csv(path, nrows=0).columns.tolist()
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"{path} lacks required columns {missing}; not usable for entropy windows")
        print(f"OK {name:24s} {path.stat().st_size / 1e6:8.1f} MB  ({len(header)} columns)")


if __name__ == "__main__":
    main()
