"""Validate and rebuild the report's Jetson tables with Python's standard library."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from jetson_analysis import analyze, read_csv, verify_sources, write_table


RAIL = re.compile(r"\bVDD_IN\s+(\d+)mW/\d+mW\b")
ENERGY_COLUMNS = (
    "seed", "n", "q1", "q2", "method", "calls", "start_ns", "end_ns",
    "samples", "coverage", "max_gap_ms", "board_window_j", "mean_board_w",
    "runtime_ms", "board_j_per_call",
)


def verify_manifest(root):
    names = [
        line.split("  ", 1)[1]
        for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    ]
    verify_sources(root, names)


def energy_windows(root):
    for seed in range(42, 46):
        folder = root / "telemetry" / "results" / f"telemetry-{seed}"
        points = []
        for line in (folder / "tegrastats.jsonl").read_text(encoding="utf-8").splitlines():
            sample = json.loads(line)
            rail = RAIL.search(sample["raw"])
            if rail:
                points.append((sample["monotonic_ns"], int(rail[1]) / 1000))
        if any(left[0] >= right[0] for left, right in zip(points, points[1:])):
            raise ValueError(f"Non-increasing telemetry samples in seed {seed}")
        rows = read_csv(folder / "raw_timings.csv")
        idle = json.loads((folder / "idle_window.json").read_text(encoding="utf-8"))
        rows.insert(0, dict(idle, method="idle", n="", q1="", q2="", calls=0))
        for row in rows:
            start, end, calls = (int(row[key]) for key in ("start_ns", "end_ns", "calls"))
            window = [(stamp, power) for stamp, power in points if start <= stamp < end]
            if len(window) < 2:
                raise ValueError(f"Insufficient telemetry points in seed {seed}")
            first, last = window[0], window[-1]
            intervals = list(zip(window, window[1:]))
            integral = sum((b - a) * (u + v) / 2 for (a, u), (b, v) in intervals)
            joules = (integral + first[1] * (first[0] - start) + last[1] * (end - last[0])) / 1e9
            gap_ms = max(b - a for (a, _), (b, _) in intervals) / 1e6
            yield (
                seed, row["n"], row["q1"], row["q2"], row["method"], calls, start, end,
                len(window), (last[0] - first[0]) / (end - start), gap_ms, joules,
                joules / ((end - start) / 1e9),
                (end - start) / calls / 1e6 if calls else "",
                joules / calls if calls else "",
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    root = Path(__file__).resolve().parent
    verify_manifest(root)
    with TemporaryDirectory(prefix="jetson-rebuild-") as scratch:
        raw = Path(scratch)
        with ZipFile(root / "raw-data.zip") as archive:
            archive.extractall(raw)
        verify_manifest(raw)
        windows = list(energy_windows(raw))
        if len(windows) != 36:
            raise ValueError("Expected 32 load and 4 idle windows")
        analyze(raw, arguments.output)
        write_table(arguments.output / "jetson_energy_windows.csv", ENERGY_COLUMNS, windows)
    print(f"Checksums verified and five Jetson tables rebuilt in {arguments.output}")


if __name__ == "__main__":
    main()
