"""Repeat the formal power windows with a sampler in a separate process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time


def collect(path):
    def stop(*_):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, stop)
    source = subprocess.Popen(
        ["tegrastats", "--interval", "100"], stdout=subprocess.PIPE, text=True,
    )
    try:
        with path.open("w", encoding="utf-8", buffering=1) as handle:
            for line in source.stdout:
                stamp = time.perf_counter_ns()
                handle.write(json.dumps({"monotonic_ns": stamp, "raw": line.strip()}) + "\n")
    finally:
        source.terminate()
        try:
            source.wait(timeout=3)
        except subprocess.TimeoutExpired:
            source.kill()
            source.wait()


def run(args):
    sys.path.insert(0, str(args.source.resolve()))
    from jetson_benchmark import (
        check_methods, fused_same_arithmetic, instance_info, profile_trials,
        resolve_methods, write_csv,
    )
    from common import random_state

    if args.sampler_cpu == args.cpu or args.sampler_cpu not in os.sched_getaffinity(0):
        raise SystemExit("A different online CPU is required for the telemetry process")
    cases = json.loads((args.source / "formal_telemetry_cases.json").read_text())
    random.Random(args.seed).shuffle(cases)
    args.any_host = False
    args.pmu = False
    args.repeats = 1
    args.seconds = 12
    environment = instance_info(args)
    environment["ordered_cases"] = cases
    environment["telemetry_sampler"] = {
        "cpu": args.sampler_cpu,
        "interval_ms": 100,
        "process": "standalone",
        "implementation_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    args.output.mkdir(parents=True)
    (args.output / "environment.json").write_text(json.dumps(environment, default=str, indent=2))
    methods = resolve_methods("kernel")
    methods["fusion_same_arithmetic"] = fused_same_arithmetic
    logger = subprocess.Popen([
        "taskset", "-c", str(args.sampler_cpu), sys.executable,
        str(Path(__file__).resolve()), "collect", str(args.output / "tegrastats.jsonl"),
    ])
    rows = []
    try:
        start = time.perf_counter_ns()
        time.sleep(args.seconds)
        idle = {"start_ns": start, "end_ns": time.perf_counter_ns()}
        (args.output / "idle_window.json").write_text(json.dumps(idle))
        for case in cases:
            _, n, q1, q2 = case
            print(f"n={n}, targets=({q1},{q2})", flush=True)
            source = random_state(n, args.seed)
            errors = check_methods(source, n, q1, q2, methods, args.seed)
            rows.extend(row for row, _ in profile_trials(case, args, source, methods, errors) if row)
            write_csv(args.output / "raw_timings.csv", rows)
        if logger.poll() is not None:
            raise RuntimeError("The tegrastats collector stopped before the workload finished")
    finally:
        logger.terminate()
        logger.wait(timeout=8)


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "collect":
        collect(Path(sys.argv[2]))
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cpu", type=int, default=5)
    parser.add_argument("--sampler-cpu", type=int, default=0)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
