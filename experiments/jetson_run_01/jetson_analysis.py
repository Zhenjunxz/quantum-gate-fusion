"""Recompute Jetson memory evidence from the archived board-level CSV files."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import isclose
from pathlib import Path
from statistics import median


EXPERIMENT1_METHODS = {"baseline", "fusion"}
FORMAL_CONDITIONS = {
    (method, policy)
    for method in ("baseline", "staged", "expanded")
    for policy in ("post_copy", "after_scrub")
}
LEGACY_CONDITIONS = {("baseline", "after_scrub"), ("legacy_staged", "after_scrub")}
EVENT_GROUPS = {
    "timing_only": set(),
    "core": {"cycles", "instructions"},
    "arm_l1_l2": {"l1d_cache_refill", "l2d_cache_refill"},
    "arm_l3": {"l3d_cache_refill", "ll_cache_rd"},
    "arm_memory_path": {"bus_access", "mem_access"},
    "arm_memory_stall": {"stall_backend_mem", "dtlb_walk"},
}
TIMING_COLUMNS = ("experiment", "n", "q1", "q2", "cache_policy", "seed", "pairs", "speedup")
PMU_COLUMNS = (
    "experiment", "n", "q1", "q2", "seed", "event", "baseline_per_call",
    "fusion_per_call", "ratio", "baseline_per_1000_amplitudes", "fusion_per_1000_amplitudes",
)
SCAN_COLUMNS = (
    "n", "q1", "q2", "seed", "event_group", "suite", "method", "metric",
    "pairs", "post_median", "scan_median", "paired_delta", "paired_ratio", "paired_ratio_pairs",
)
LEGACY_COLUMNS = ("n", "q1", "q2", "seed", "event_group", "pairs", "paired_speedup")


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        return list(csv.DictReader(source))


def verify_sources(root, names):
    manifest = {}
    for line in (root / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        manifest[name.removeprefix("./")] = digest
    for name in names:
        digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
        require(manifest.get(name) == digest, f"Missing or invalid checksum for {root / name}")


def write_table(path, headings, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        out = csv.writer(target)
        out.writerow(headings)
        out.writerows(rows)


def dimensions(row):
    return tuple(int(row[key]) for key in ("n", "q1", "q2"))


def experiment1(root, output):
    timing_files = [f"timing-{seed}/raw_timings.csv" for seed in range(42, 45)]
    pmu_files = [f"pmu-{seed}/pmu.csv" for seed in range(42, 46)]
    verify_sources(root, timing_files + pmu_files)

    by_round = defaultdict(dict)
    for name in timing_files:
        file_seed = int(name.split("/")[0].split("-")[1])
        for row in read_csv(root / name):
            method = row["method"]
            if method not in EXPERIMENT1_METHODS:
                continue
            n, q1, q2 = dimensions(row)
            seed = int(row["seed"])
            elapsed = int(row["end_ns"]) - int(row["start_ns"])
            policy = row["cache_policy"]
            require(
                seed == file_seed and int(row["calls"]) == 1 and elapsed > 0
                and elapsed == float(row["ns_per_call"]) and int(row["state_bytes"]) == 16 * 2**n
                and policy in {"post_copy", "after_scrub"},
                f"Invalid time or sample metadata in {name}",
            )
            key = (row["experiment"], n, q1, q2, policy, seed, int(row["repeat"]))
            require(method not in by_round[key], f"Repeated method in {name}: {key}")
            by_round[key][method] = elapsed

    require(len(by_round) == 6660, f"Expected 6,660 paired Jetson experiment 1 rounds, got {len(by_round)}")
    by_seed = defaultdict(list)
    for key, methods in by_round.items():
        require(methods.keys() == EXPERIMENT1_METHODS, f"Missing method in timing round: {key}")
        by_seed[key[:-1]].append(methods["baseline"] / methods["fusion"])
    require(len(by_seed) == 222 and all(len(v) == 30 for v in by_seed.values()), "Incomplete experiment 1 timing matrix")
    write_table(
        output / "jetson_timing_by_seed.csv", TIMING_COLUMNS,
        ((*key, len(values), median(values)) for key, values in sorted(by_seed.items())),
    )

    counters = defaultdict(dict)
    outcomes = Counter()
    fingerprints = {}
    for name in pmu_files:
        file_seed = int(name.split("/")[0].split("-")[1])
        for row in read_csv(root / name):
            method = row["method"]
            if method not in EXPERIMENT1_METHODS:
                continue
            event = row["event"]
            fingerprint = (row["group"], int(row["event_type"]), int(row["event_config"], 0))
            require(fingerprints.setdefault(event, fingerprint) == fingerprint, f"Changed PMU definition: {event}")
            seed = int(row["seed"])
            key = (row["experiment"], *dimensions(row), seed, event)
            require(seed == file_seed and method not in counters[key], f"Invalid or duplicate PMU result: {key}")
            outcomes[row["status"]] += 1
            if row["status"] == "ok":
                count = int(row["count"])
                enabled = int(row["enabled_ns"])
                running = int(row["running_ns"])
                calls = int(row["calls"])
                require(count >= 0 and calls > 0 and 0 < running <= enabled, f"Invalid PMU count: {key}")
                per_call = count / calls
                require(isclose(per_call, float(row["per_call"]), rel_tol=1e-12), f"Invalid per-call count: {key}")
                counters[key][method] = per_call
            else:
                counters[key][method] = None

    require(sum(outcomes.values()) == 2240 and outcomes["ok"] == 1840, f"Unexpected PMU outcomes: {outcomes}")
    pmu_rows = []
    for key, methods in sorted(counters.items()):
        require(methods.keys() == EXPERIMENT1_METHODS, f"Missing method in PMU pair: {key}")
        baseline, fusion = methods["baseline"], methods["fusion"]
        if baseline is None or fusion is None:
            continue
        amplitudes = 2**key[1]
        pmu_rows.append((
            *key, baseline, fusion, fusion / baseline if baseline > 0 else "",
            baseline / amplitudes * 1_000, fusion / amplitudes * 1_000,
        ))
    require(len(pmu_rows) == 920, f"Expected 920 valid paired PMU rows, got {len(pmu_rows)}")
    write_table(output / "jetson_pmu_by_seed.csv", PMU_COLUMNS, pmu_rows)


def load_paired_batch(root, seed):
    folder = root / f"paired-{seed}"
    metadata = json.loads((folder / "environment.json").read_text(encoding="utf-8"))
    declared = metadata["event_groups"]
    require(
        metadata["measurement_host"] == "jetson" and metadata["affinity"] == [5]
        and metadata["settings"]["seed"] == seed and metadata["settings"]["repeats"] == 18
        and {group: set(events) for group, events in declared.items()} == EVENT_GROUPS,
        f"Unexpected collection settings: {folder}",
    )

    timing = read_csv(folder / "timings.csv")
    pmu = read_csv(folder / "pmu.csv")
    require(len(timing) == 1512 and len(pmu) == 2520, f"Incomplete paired batch: {folder}")
    by_id = {r["trial_id"]: r for r in timing}
    require(len(by_id) == len(timing), f"Duplicate trial IDs: {folder}")
    events_by_call = defaultdict(dict)
    for row in pmu:
        identity, event = row["trial_id"], row["event"]
        require(identity in by_id, f"PMU row lacks same-call elapsed time: {identity}")
        event_group = by_id[identity]["event_group"]
        event_config = [int(row["event_type"]), int(row["event_config"], 0)]
        require(
            event_config == declared[event_group].get(event) and event not in events_by_call[identity],
            f"Unexpected or duplicate PMU event {event} for {identity}",
        )
        enabled, running, count = (int(row[key]) for key in ("enabled_ns", "running_ns", "count"))
        require(
            row["status"] == "ok" and count >= 0 and 0 < running <= enabled and running / enabled >= 0.99,
            f"Invalid PMU sample: {identity}, {event}",
        )
        events_by_call[identity][event] = count

    blocks = defaultdict(dict)
    for identity, row in by_id.items():
        n, q1, q2 = dimensions(row)
        group, suite, repeat = row["event_group"], row["suite"], int(row["repeat"])
        duration = int(row["elapsed_ns"])
        require(
            n == 22 and (q1, q2) in {(1, 5), (4, 8)} and int(row["seed"]) == seed
            and row["calls"] == "1" and 1 <= repeat <= 18 and duration > 0
            and duration == int(row["end_ns"]) - int(row["start_ns"])
            and int(row["state_bytes"]) == 16 * 2**n and events_by_call[identity].keys() == EVENT_GROUPS[group],
            f"Incorrect trial metadata, duration, or event set: {identity}",
        )
        key = n, q1, q2, group, suite, repeat
        condition = row["method"], row["cache_policy"]
        require(condition not in blocks[key], f"Repeated condition in paired block: {key}")
        blocks[key][condition] = {"time_ms": duration / 1_000_000, **events_by_call[identity]}
    expected = {
        (22, q1, q2, group, suite, repeat)
        for q1, q2 in ((1, 5), (4, 8))
        for group in EVENT_GROUPS
        for suite in (("six_conditions", "legacy_replay") if q1 == 4 else ("six_conditions",))
        for repeat in range(1, 19)
    }
    require(blocks.keys() == expected, f"Missing or unexpected paired blocks: {folder}")
    return blocks


def paired_experiment2(root, output):
    names = [f"paired-{seed}/{name}" for seed in range(42, 46) for name in ("environment.json", "timings.csv", "pmu.csv")]
    verify_sources(root, names)
    pairs = defaultdict(list)
    legacy = defaultdict(list)
    for seed in range(42, 46):
        for (n, q1, q2, group, suite, _), block in load_paired_batch(root, seed).items():
            base = n, q1, q2, seed, group
            expected_conditions = FORMAL_CONDITIONS if suite == "six_conditions" else LEGACY_CONDITIONS
            require(block.keys() == expected_conditions, f"Incomplete condition block: {base}, {suite}")
            if suite == "legacy_replay":
                legacy[base].append(
                    block["baseline", "after_scrub"]["time_ms"] / block["legacy_staged", "after_scrub"]["time_ms"]
                )
                continue
            for method in ("baseline", "staged", "expanded"):
                post = block[method, "post_copy"]
                scan = block[method, "after_scrub"]
                for metric in post:
                    pairs[(*base, suite, method, metric)].append((post[metric], scan[metric]))

    scan_rows = []
    for key, observations in sorted(pairs.items()):
        require(len(observations) == 18, f"Expected 18 within-round scan pairs for {key}")
        post, scan = zip(*observations)
        deltas = [b - a for a, b in observations]
        ratios = [b / a for a, b in observations if a > 0]
        scan_rows.append((
            *key, len(observations), median(post), median(scan), median(deltas),
            median(ratios) if ratios else "", len(ratios),
        ))
    write_table(output / "jetson_scan_by_seed.csv", SCAN_COLUMNS, scan_rows)
    write_table(
        output / "jetson_legacy_by_seed.csv", LEGACY_COLUMNS,
        ((*key, len(values), median(values)) for key, values in sorted(legacy.items())),
    )


def analyze(jetson: Path, output: Path):
    """Write seed-level tables. PMU ratio is fusion/baseline, scan ratio is scan/post."""
    output.mkdir(parents=True, exist_ok=True)
    experiment1(jetson / "completed" / "results", output)
    paired_experiment2(jetson / "experiment2-paired-run" / "results", output)
