"""Derive PMU ratios and report telemetry aligned to measured workload windows."""

import argparse
import csv
import json
from pathlib import Path
import re
from statistics import mean

from benchmark import write_csv


RATIOS = {
    "cpi": ("cycles", "instructions"),
    "l1d_load_miss_ratio": ("l1d_load_misses", "l1d_loads"),
    "llc_load_miss_ratio": ("llc_load_misses", "llc_loads"),
    "dtlb_load_miss_ratio": ("dtlb_load_misses", "dtlb_loads"),
    "branch_miss_ratio": ("branch_misses", "branches"),
}
IDENTITY = ("experiment", "n", "q1", "q2", "seed", "repeat", "method", "group")


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def pmu_ratios(path):
    groups = {}
    for row in read_csv(path):
        key = tuple(row[field] for field in IDENTITY)
        groups.setdefault(key, {})[row["event"]] = row
    for key, events in groups.items():
        for metric, (numerator, denominator) in RATIOS.items():
            if numerator not in events and denominator not in events:
                continue
            one, two = events.get(numerator), events.get(denominator)
            valid = one and two and one["status"] == two["status"] == "ok"
            value = int(one["count"]) / int(two["count"]) if valid and int(two["count"]) else ""
            yield {**dict(zip(IDENTITY, key)), "metric": metric, "value": value,
                   "status": "ok" if value != "" else "unavailable"}


def parse_sample(raw):
    stats = {}
    emc = re.search(r"\bEMC_FREQ\s+(\d+)%?(?:@(\d+))?", raw)
    if emc:
        # A bare EMC number may be MHz when utilization is unavailable.
        if "%" in emc.group():
            stats["emc_util_pct"] = float(emc[1])
            if emc[2]:
                stats["emc_mhz"] = float(emc[2])
        else:
            stats["emc_mhz"] = float(emc[1])
    for zone, temp in re.findall(r"\b([\w-]+)@(-?[0-9.]+)C\b", raw):
        stats[f"temperature_{zone}_c"] = float(temp)
    for rail, power in re.findall(r"\b([A-Z][A-Z0-9_]+)\s+(\d+)mW/\d+mW", raw):
        stats[f"power_{rail}_mw"] = float(power)
    gpu = re.search(r"\bGR3D_FREQ (\d+)%", raw)
    if gpu:
        stats["gpu_util_pct"] = float(gpu[1])
    cpu = re.search(r"\bCPU \[([^\]]+)\]", raw)
    if cpu:
        for index, core in enumerate(cpu[1].split(",")):
            match = re.fullmatch(r"(\d+)%@(\d+)", core.strip())
            if match:
                stats[f"cpu_{index}_util_pct"] = float(match[1])
                stats[f"cpu_{index}_mhz"] = float(match[2])
    return stats


def telemetry(directory):
    lines = (directory / "tegrastats.jsonl").read_text(encoding="utf-8").splitlines()
    samples = [json.loads(line) for line in lines]
    windows = read_csv(directory / "raw_timings.csv")
    idle = directory / "idle_window.json"
    if idle.exists():
        windows.insert(0, {"method": "idle", **json.loads(idle.read_text(encoding="utf-8"))})
    for row in windows:
        start, end = int(row["start_ns"]), int(row["end_ns"])
        metrics = {}
        for sample in samples:
            stamp = sample["monotonic_ns"]
            # Exclude interval samples straddling the initial boundary.
            if start + 100_000_000 <= stamp <= end:
                for metric, value in parse_sample(sample["raw"]).items():
                    metrics.setdefault(metric, []).append((stamp, value))
        for metric, observed in sorted(metrics.items()):
            coverage = (observed[-1][0] - observed[0][0]) / (end - start)
            rate = row.get("calls")
            energy = ""
            if metric.startswith("power_") and rate and len(observed) >= 10 and coverage >= 0.8:
                # Within-window board-rail estimate based on measured throughput.
                # The mean is weighted by host-observed sample spacing.
                integral = sum((b[0] - a[0]) * (a[1] + b[1]) / 2
                               for a, b in zip(observed, observed[1:]))
                avg_mw = integral / (observed[-1][0] - observed[0][0])
                energy = avg_mw * (end - start) / 1e12 / int(rate)
            yield {**{key: row.get(key, "") for key in IDENTITY if key != "group"},
                   "metric": metric, "samples": len(observed), "sample_span_fraction": coverage,
                   "sample_mean": mean(value for _, value in observed),
                   "sample_min": min(value for _, value in observed),
                   "sample_max": max(value for _, value in observed),
                   "rail_energy_estimate_j_per_call": energy}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    directory = parser.parse_args().directory
    if (directory / "pmu.csv").exists():
        rows = list(pmu_ratios(directory / "pmu.csv"))
        if rows:
            write_csv(directory / "pmu_ratios.csv", rows)
    if (directory / "tegrastats.jsonl").exists():
        rows = list(telemetry(directory))
        if rows:
            write_csv(directory / "tegrastats_summary.csv", rows)
        else:
            print("No valid tegrastats samples were aligned to workload windows.")


if __name__ == "__main__":
    main()
