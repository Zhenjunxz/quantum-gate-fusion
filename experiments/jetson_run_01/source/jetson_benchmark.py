"""Paired H-gate experiments and memory-hierarchy controls on Jetson Linux."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import shutil
import subprocess
from statistics import median
import threading
import time

# Set thread limits before importing numerical libraries.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[variable] = "1"

from numba import njit
import numba
import numpy as np

from benchmark import resolve_methods, source_identity, write_csv
from common import random_state
from d_oracle import expected_amplitude, sample_output_indices


@njit(cache=True)
def fused_same_arithmetic(state, q1, q2):
    """Fuse memory passes while preserving the baseline's arithmetic stages."""
    first, second = 1 << q1, 1 << q2
    lo, hi = min(first, second), max(first, second)
    scale = 1.0 / np.sqrt(2.0)
    for block in range(0, state.size, 2 * hi):
        for group in range(0, hi, 2 * lo):
            for offset in range(lo):
                i = block + group + offset
                j, k, l = i + first, i + second, i + first + second
                a, b, c, d = state[i], state[j], state[k], state[l]
                ab, ba = (a + b) * scale, (a - b) * scale
                cd, dc = (c + d) * scale, (c - d) * scale
                state[i], state[k] = (ab + cd) * scale, (ab - cd) * scale
                state[j], state[l] = (ba + dc) * scale, (ba - dc) * scale


@njit(cache=True)
def clear_cache_candidate(scratch):
    for index in range(0, scratch.size, 64):
        scratch[index] ^= 1


@njit(cache=False)
def repeat_kernel(kernel, state, q1, q2, count):
    for _ in range(count):
        kernel(state, q1, q2)


@njit(cache=True)
def copy_pass(source, destination, count):
    for _ in range(count):
        for index in range(source.size):
            destination[index] = source[index]


def cases_for(suite):
    if suite == "pilot":
        return [("pilot", 12, 0, 1), ("pilot", 20, 0, 5), ("pilot", 20, 4, 0)]
    if suite == "profile":
        return [("profile", 12, 0, 1), ("profile", 16, 0, 1), ("profile", 22, 0, 1),
                ("profile", 22, 0, 10), ("profile", 22, 2, 3), ("profile", 24, 0, 1)]
    return (
        [("A", n, 0, 1) for n in (8, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 22, 24)]
        + [("B_spacing", n, 0, q) for n in (16, 22) for q in (1, 2, 3, 5, 10, n - 1)]
        + [("B_shift", n, a, b) for n in (16, 22)
           for a, b in ((1, 2), (2, 3), (5, 6), (1, 5), (2, 6), (4, 8))]
    )


def check_methods(source, n, q1, q2, methods, seed):
    indices = sample_output_indices(n, q1, q2, seed=seed)
    expected = [expected_amplitude(source, index, q1, q2) for index in indices]
    errors = {}
    for name, method in methods.items():
        state = source.copy()
        method(state, q1, q2)
        observed = state[np.array(indices)]
        np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-13)
        errors[name] = float(np.max(np.abs(observed - expected)))
    return errors


def instance_info(args):
    model_path = Path("/proc/device-tree/model")
    model = model_path.read_bytes().rstrip(b"\0").decode(errors="replace") if model_path.exists() else ""
    if not args.any_host and (platform.machine() != "aarch64" or "Jetson" not in model):
        raise SystemExit("Run on Jetson or explicitly use --any-host for a functional check.")
    topology = {}
    if hasattr(os, "sched_getaffinity"):
        available = os.sched_getaffinity(0)
        cpu = max(available) if args.cpu is None else args.cpu
        if cpu not in available:
            raise SystemExit(f"CPU {cpu} is outside the current affinity mask {sorted(available)}")
        os.sched_setaffinity(0, {cpu})
        for leaf in Path(f"/sys/devices/system/cpu/cpu{cpu}/cache").glob("index*"):
            topology[leaf.name] = {
                key: (leaf / key).read_text().strip()
                for key in ("level", "type", "size", "coherency_line_size", "shared_cpu_list")
            }
    env = {
        "model": model, "platform": platform.platform(), "python": platform.python_version(),
        "numpy": np.__version__, "numba": numba.__version__, "cache": topology,
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [],
        "settings": vars(args), "measurement_host": "jetson" if "Jetson" in model else "functional_check",
        "utc_start_ns": time.time_ns(), "monotonic_start_ns": time.perf_counter_ns(),
        **source_identity(),
    }
    if env["git_commit"] is None:
        revision = Path(__file__).with_name("SOURCE_REVISION")
        if revision.is_file():
            env["git_commit"] = revision.read_text(encoding="ascii").strip()
    for path in (Path(__file__), Path(__file__).with_name("jetson_pmu.py")):
        env["source_sha256"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in ("/etc/nv_tegra_release", "/proc/sys/kernel/perf_event_paranoid", "/proc/meminfo"):
        if Path(path).is_file():
            env[path] = Path(path).read_text().strip()
    if shutil.which("nvpmodel"):
        mode = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10)
        env["nvpmodel"] = (mode.stdout + mode.stderr).strip()
    return env


def sampler(output):
    command = shutil.which("tegrastats")
    if command is None:
        return None
    process = subprocess.Popen([command, "--interval", "100"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)

    def read_samples():
        with (output / "tegrastats.jsonl").open("w", encoding="utf-8") as handle:
            for line in process.stdout:
                sample = {"monotonic_ns": time.perf_counter_ns(), "raw": line.strip()}
                handle.write(json.dumps(sample) + "\n")

    thread = threading.Thread(target=read_samples)
    thread.start()
    return process, thread


def make_row(experiment, n, q1, q2, seed, repeat, order, name, policy, count, start, end, error):
    size = (1 << n) * 16
    logical_bytes = size * (4 if name == "baseline" else 2)
    if end <= start:
        raise RuntimeError("Clock resolution too coarse for the measured interval.")
    return dict(
        experiment=experiment, n=n, q1=q1, q2=q2, gap=abs(q2 - q1),
        q1_stride_bytes=16 << q1, q2_stride_bytes=16 << q2, state_bytes=size,
        seed=seed, repeat=repeat, order=order, method=name, cache_policy=policy, calls=count,
        start_ns=start, end_ns=end, ns_per_call=(end - start) / count,
        logical_bytes_per_call=logical_bytes,
        logical_gb_s=logical_bytes * count / (end - start), max_sample_error=error,
    )


def time_trials(case, args, source, methods, errors, scratch):
    experiment, n, q1, q2 = case
    state = np.empty_like(source)
    methods = list(methods.items())
    policies = ["post_copy"] if scratch is None else ["post_copy", "after_scrub"]
    for repeat in range(args.repeats):
        policy_order = policies if repeat % 2 == 0 else list(reversed(policies))
        for policy in policy_order:
            rotation = repeat % len(methods)
            ordered = methods[rotation:] + methods[:rotation]
            if repeat // len(methods) % 2:
                ordered.reverse()
            for order, (name, method) in enumerate(ordered):
                np.copyto(state, source)
                if policy == "after_scrub":
                    clear_cache_candidate(scratch)
                start = time.perf_counter_ns()
                method(state, q1, q2)
                end = time.perf_counter_ns()
                yield make_row(experiment, n, q1, q2, args.seed, repeat, order, name,
                               policy, 1, start, end, errors[name])


def profile_trials(case, args, source, methods, errors):
    if args.pmu:
        from jetson_pmu import EVENT_GROUPS, arm_event_groups, measure

        event_groups = {**EVENT_GROUPS, **arm_event_groups()}

    experiment, n, q1, q2 = case
    state = source.copy()
    tasks = {name: (lambda count, kernel=kernel: repeat_kernel(kernel, state, q1, q2, count))
             for name, kernel in methods.items()}
    tasks["copy"] = lambda count: copy_pass(source, state, count)
    batches = {}
    for name, run in tasks.items():
        run(1)
        pilot_calls = min(4096, max(4, (1 << 22) // (1 << n)))
        start = time.perf_counter_ns()
        run(pilot_calls)
        duration = max(time.perf_counter_ns() - start, 1)
        batches[name] = min(10_000_000, max(1, round(args.seconds * 1e9 * pilot_calls / duration)))
    for repeat in range(args.repeats):
        ordered = list(tasks)
        rotation = (repeat + args.seed) % len(ordered)
        ordered = ordered[rotation:] + ordered[:rotation]
        for order, name in enumerate(ordered):
            np.copyto(state, source)
            count = batches[name]
            start = time.perf_counter_ns()
            tasks[name](count)
            end = time.perf_counter_ns()
            row = make_row(experiment, n, q1, q2, args.seed, repeat, order, name,
                           "reused_buffer", count, start, end, errors.get(name, ""))
            yield row, []
            if not args.pmu or repeat >= args.pmu_repeats:
                continue
            for group, events in event_groups.items():
                np.copyto(state, source)
                results = measure(events, lambda: tasks[name](count))
                counters = [
                    dict(experiment=experiment, n=n, q1=q1, q2=q2, seed=args.seed, repeat=repeat,
                         method=name, calls=count, group=group, event=event,
                         event_type=events[event][0], event_config=hex(events[event][1]),
                         count=value.get("count", ""), enabled_ns=value.get("enabled_ns", ""),
                         running_ns=value.get("running_ns", ""), status=value["status"],
                         per_call=value["count"] / count if value["status"] == "ok" else "")
                    for event, value in results.items()
                ]
                yield None, counters


def summaries(rows):
    pairs = {}
    for row in rows:
        case = (row["experiment"], row["n"], row["q1"], row["q2"], row["seed"], row["cache_policy"])
        pairs.setdefault(case, {}).setdefault(row["repeat"], {})[row["method"]] = row["ns_per_call"]
    for (exp, n, q1, q2, seed, policy), trials in pairs.items():
        for method in ("fusion", "fusion_same_arithmetic", "copy"):
            joint = [(values["baseline"], values[method]) for values in trials.values()
                     if "baseline" in values and method in values]
            if not joint:
                continue
            ratios = [base / elapsed for base, elapsed in joint]
            lower, upper = np.percentile(ratios, (25, 75))
            yield dict(experiment=exp, n=n, q1=q1, q2=q2, seed=seed, cache_policy=policy,
                       method=method, pairs=len(joint), baseline_median_ns=median(x[0] for x in joint),
                       method_median_ns=median(x[1] for x in joint),
                       paired_ratio_median=median(ratios), ratio_q25=lower, ratio_q75=upper)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("pilot", "timing", "profile"), default="pilot")
    parser.add_argument("--output", type=Path, required=True, help="New directory for this run.")
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", type=int)
    parser.add_argument("--max-n", type=int, default=24)
    parser.add_argument("--scrub-mib", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=2.0)
    parser.add_argument("--pmu", action="store_true")
    parser.add_argument("--pmu-repeats", type=int, default=3)
    parser.add_argument("--telemetry", action="store_true")
    parser.add_argument("--any-host", action="store_true", help="Allow labeled functional checks off Jetson.")
    parser.add_argument("--case-plan", type=Path, help="JSON list of [label, n, q1, q2] cases.")
    parser.add_argument("--shuffle-cases", action="store_true", help="Reorder cases deterministically using the seed.")
    args = parser.parse_args()
    if args.repeats < 1 or not 2 <= args.max_n <= 24 or not 0 <= args.scrub_mib <= 128:
        parser.error("Use positive repeats, max-n in 2..24, and scrub-mib in 0..128.")
    if not 0.01 <= args.seconds <= 20 or not 1 <= args.pmu_repeats <= 20:
        parser.error("Use seconds in 0.01..20 and pmu-repeats in 1..20.")
    if args.suite != "profile" and (args.pmu or args.telemetry):
        parser.error("--pmu and --telemetry require --suite profile.")
    if args.pmu and platform.system() != "Linux":
        parser.error("--pmu requires Linux.")
    planned = json.loads(args.case_plan.read_text()) if args.case_plan else cases_for(args.suite)
    if any(not (2 <= n <= 24 and 0 <= q1 < n and 0 <= q2 < n and q1 != q2)
           for _, n, q1, q2 in planned):
        parser.error("Invalid n or target positions in case plan.")
    cases = [case for case in planned if case[1] <= args.max_n]
    if not cases:
        parser.error("No cases fit --max-n.")
    if args.shuffle_cases:
        random.Random(args.seed).shuffle(cases)
    env = instance_info(args)
    env["ordered_cases"] = cases
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "environment.json").write_text(json.dumps(env, default=str, indent=2), encoding="utf-8")
    methods = resolve_methods("kernel")
    methods["fusion_same_arithmetic"] = fused_same_arithmetic
    scratch = None
    if args.suite != "profile" and args.scrub_mib:
        scratch = np.ones(args.scrub_mib * (1 << 20), dtype=np.uint8)
        clear_cache_candidate(scratch)
    monitor = sampler(args.output) if args.telemetry else None
    if args.telemetry:
        (args.output / "telemetry-status.txt").write_text(
            "tegrastats started\n" if monitor else "tegrastats executable unavailable\n", encoding="utf-8")
    rows, counters = [], []
    try:
        if monitor:
            idle_start = time.perf_counter_ns()
            time.sleep(max(2.0, args.seconds))
            idle = {"start_ns": idle_start, "end_ns": time.perf_counter_ns()}
            (args.output / "idle_window.json").write_text(json.dumps(idle), encoding="utf-8")
        for case in cases:
            experiment, n, q1, q2 = case
            print(f"{experiment}: n={n}, targets=({q1},{q2})", flush=True)
            source = random_state(n, args.seed)
            # The independent oracle and jit compilation finish before timing.
            errors = check_methods(source, n, q1, q2, methods, args.seed)
            if args.suite == "profile":
                for row, metrics in profile_trials(case, args, source, methods, errors):
                    if row:
                        rows.append(row)
                    counters.extend(metrics)
            else:
                rows.extend(time_trials(case, args, source, methods, errors, scratch))
            del source
            write_csv(args.output / "raw_timings.csv", rows)
            write_csv(args.output / "summary.csv", list(summaries(rows)))
            if counters:
                write_csv(args.output / "pmu.csv", counters)
    finally:
        if monitor:
            process, thread = monitor
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            thread.join()


if __name__ == "__main__":
    main()
