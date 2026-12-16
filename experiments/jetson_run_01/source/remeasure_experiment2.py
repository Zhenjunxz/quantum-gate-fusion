"""Pair wall time and Linux PMU events on each Jetson kernel invocation."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import random
import struct
import sys
import time

from experiment2 import CASES, FORMULAS, POLICIES, make_fusion


CONDITIONS = tuple((name, policy) for name in ("baseline", *FORMULAS) for policy in POLICIES)
LEGACY = (("baseline", "after_scrub"), ("legacy_staged", "after_scrub"))


def ordered_trials(conditions, repeats, seed):
    labels = list(conditions)
    random.Random(seed).shuffle(labels)
    width = len(labels)
    # Williams design: each condition occupies each position equally in every full block.
    offsets = (0, 1, 5, 2, 4, 3) if width == 6 else (0, 1)
    for repeat in range(repeats):
        for position, offset in enumerate(offsets, 1):
            name, policy = labels[(offset + repeat) % width]
            yield repeat + 1, position, name, policy


def read_counter(fd):
    return struct.unpack("=QQQ", os.read(fd, 24))


def pmu_delta(current, previous):
    # RESET clears counts. Enabled/running times are cumulative until the FD closes.
    count, enabled, running = current
    enabled -= previous[1]
    running -= previous[2]
    return dict(
        count=count, enabled_ns=enabled, running_ns=running,
        status="ok" if 0 < running <= enabled and running / enabled >= 0.99 else "low_coverage",
    )


def collect_group(suite, conditions, events, context, metadata, repeats, methods, errors, source, state, scratch):
    import numpy as np
    from jetson_benchmark import clear_cache_candidate

    if events:
        from fcntl import ioctl
        from jetson_pmu import RESET, ENABLE, DISABLE

    rows, counts = [], []
    with context as (fds, failures):
        leader = next(iter(fds.values()), None)
        previous = {name: read_counter(fd) for name, fd in fds.items()}
        seed, q1, q2 = (metadata[key] for key in ("seed", "q1", "q2"))
        for repeat, position, method, policy in ordered_trials(conditions, repeats, seed * 100 + q1):
            kernel = methods[method]
            if leader is not None:
                ioctl(leader, RESET, 1)
            np.copyto(state, source)
            if policy == "after_scrub":
                clear_cache_candidate(scratch)
            if leader is not None:
                ioctl(leader, ENABLE, 1)
            try:
                start = time.perf_counter_ns()
                kernel(state, q1, q2)
                end = time.perf_counter_ns()
            finally:
                if leader is not None:
                    ioctl(leader, DISABLE, 1)
            trial_id = f"{seed}-{q1}-{q2}-{suite}-{metadata['event_group']}-{repeat}-{position}"
            rows.append(dict(
                trial_id=trial_id, **metadata, suite=suite, repeat=repeat, position=position,
                method=method, cache_policy=policy, calls=1, start_ns=start, end_ns=end,
                elapsed_ns=end - start, max_sample_error=errors[method],
            ))
            for name, (event_type, config) in events.items():
                if name in fds:
                    current = read_counter(fds[name])
                    capture = pmu_delta(current, previous[name])
                    previous[name] = current
                else:
                    capture = dict(count="", enabled_ns="", running_ns="", status=failures[name]["status"])
                counts.append(dict(
                    trial_id=trial_id, event=name, event_type=event_type, event_config=hex(config), **capture,
                ))
    return rows, counts


def read_sysfs(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        return os.read(fd, 4096).decode("ascii").strip()
    finally:
        os.close(fd)


def hardware_snapshot(cpu):
    sysfs = Path("/sys")
    frequency = sysfs / f"devices/system/cpu/cpu{cpu}/cpufreq"
    values = {"unavailable": {}}
    for name in ("scaling_governor", "scaling_cur_freq", "scaling_min_freq", "scaling_max_freq"):
        path = frequency / name
        try:
            values[name] = read_sysfs(path)
        except (OSError, ValueError) as exc:
            values["unavailable"][name] = str(exc)
    for zone in sorted((sysfs / "class/thermal").glob("thermal_zone*")):
        try:
            label = read_sysfs(zone / "type")
            values[f"thermal_{label}_millic"] = int(read_sysfs(zone / "temp"))
        except (OSError, ValueError) as exc:
            values["unavailable"][zone.name] = str(exc)
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cpu", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=18)
    parser.add_argument("--functional-check", action="store_true")
    args = parser.parse_args()
    if args.repeats < 6 or args.repeats % 6:
        parser.error("--repeats must be a positive multiple of six")
    os.environ.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
    )
    sys.path.insert(0, str(args.source.resolve()))
    import numpy as np
    from benchmark import resolve_methods, write_csv
    from common import random_state
    from jetson_benchmark import check_methods, clear_cache_candidate, fused_same_arithmetic, instance_info

    args.any_host = args.functional_check
    env = instance_info(args)
    env["remeasurement_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    env["formula_source_sha256"] = hashlib.sha256(Path(__file__).with_name("experiment2.py").read_bytes()).hexdigest()
    boot = Path("/proc/sys/kernel/random/boot_id")
    env["boot_id"] = boot.read_text().strip() if boot.is_file() else ""
    env["scratch_bytes"] = 32 * (1 << 20)
    cases = tuple((10, q1, q2) for _, q1, q2 in CASES) if args.functional_check else CASES
    env["cases"] = cases = cases[::-1] if args.seed % 2 else cases
    groups = {"timing_only": {}}
    if not args.functional_check:
        if not env["nvpmodel"].startswith("NV Power Mode: 15W"):
            raise RuntimeError("The original Jetson experiment used 15W mode")
        from jetson_pmu import EVENT_GROUPS, arm_event_groups, counters

        groups["core"] = EVENT_GROUPS["core"]
        groups.update((name, events) for name, events in arm_event_groups().items() if events and name != "arm_branch")
    names = list(groups)
    shift = (args.seed - 42) % len(names)
    env["group_order"] = names = names[shift:] + names[:shift]
    env["event_groups"] = groups
    env["conditions"] = CONDITIONS
    env["legacy_replay"] = LEGACY

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "environment.json").write_text(json.dumps(env, default=str, indent=2))
    methods = {
        "baseline": resolve_methods("kernel")["baseline"],
        "staged": make_fusion(False),
        "expanded": make_fusion(True),
        "legacy_staged": fused_same_arithmetic,
    }
    scratch = np.ones(env["scratch_bytes"], dtype=np.uint8)
    clear_cache_candidate(scratch)
    timings, counts, snapshots = [], [], []
    for n, q1, q2 in cases:
        source = random_state(n, args.seed)
        state = np.empty_like(source)
        errors = check_methods(source, n, q1, q2, methods, args.seed)
        for group in names:
            events = groups[group]
            metadata = dict(n=n, q1=q1, q2=q2, seed=args.seed, state_bytes=source.nbytes, event_group=group)
            suites = [("six_conditions", CONDITIONS)]
            if (q1, q2) == (4, 8):
                suites.append(("legacy_replay", LEGACY))
            for suite, conditions in suites:
                print(f"seed={args.seed} targets=({q1},{q2}) group={group} suite={suite}", flush=True)
                current = dict(**metadata, suite=suite, before=hardware_snapshot(args.cpu))
                context = counters(events) if events else nullcontext(({}, {}))
                trial_rows, event_rows = collect_group(
                    suite, conditions, events, context, metadata,
                    args.repeats, methods, errors, source, state, scratch,
                )
                current["after"] = hardware_snapshot(args.cpu)
                snapshots.append(current)
                timings.extend(trial_rows)
                counts.extend(event_rows)
            write_csv(args.output / "timings.csv", timings)
            if counts:
                write_csv(args.output / "pmu.csv", counts)
            (args.output / "hardware_snapshots.json").write_text(json.dumps(snapshots, indent=2))
    if not args.functional_check and not any(r["status"] == "ok" for r in counts if r["event"] == "cycles"):
        raise RuntimeError("The Jetson cycle counter returned no valid samples")
    validation = dict(timings=len(timings), pmu_events=len(counts), pmu_status=Counter(r["status"] for r in counts))
    (args.output / "complete.json").write_text(json.dumps(validation, indent=2))


if __name__ == "__main__":
    main()
