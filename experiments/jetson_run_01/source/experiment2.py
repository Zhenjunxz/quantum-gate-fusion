"""Measure the two H formulas through a shared state-vector traversal."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time


CASES = ((22, 4, 8), (22, 1, 5))
FORMULAS = ("staged", "expanded")
POLICIES = ("post_copy", "after_scrub")
CONDITIONS = tuple((formula, policy) for formula in FORMULAS for policy in POLICIES)


def make_fusion(expanded):
    from numba import njit
    import numpy as np

    @njit(nogil=True)
    def fused(state, q1, q2):
        first, second = 1 << q1, 1 << q2
        low, high = min(first, second), max(first, second)
        scale = 1.0 / np.sqrt(2.0)
        for block in range(0, state.size, 2 * high):
            for group in range(0, high, 2 * low):
                for offset in range(low):
                    i = block + group + offset
                    j, k, fourth = i + first, i + second, i + first + second
                    a, b, c, d = state[i], state[j], state[k], state[fourth]
                    if expanded:
                        out_i = (a + b + c + d) * 0.5
                        out_j = (a - b + c - d) * 0.5
                        out_k = (a + b - c - d) * 0.5
                        out_fourth = (a - b - c + d) * 0.5
                    else:
                        ab, ba = (a + b) * scale, (a - b) * scale
                        cd, dc = (c + d) * scale, (c - d) * scale
                        out_i, out_j = (ab + cd) * scale, (ba + dc) * scale
                        out_k, out_fourth = (ab - cd) * scale, (ba - dc) * scale
                    state[i] = out_i
                    state[j] = out_j
                    state[k] = out_k
                    state[fourth] = out_fourth

    return fused


def ordered_trials(repeats, seed):
    order = list(CONDITIONS)
    random.Random(seed).shuffle(order)
    for repeat in range(repeats):
        shift = repeat % len(order)
        rotated = order[shift:] + order[:shift]
        if repeat // len(order) % 2:
            rotated.reverse()
        for position, (formula, policy) in enumerate(rotated):
            yield repeat + 1, position + 1, formula, policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--cpu", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--pmu-repeats", type=int, default=12)
    parser.add_argument("--functional-check", action="store_true")
    args = parser.parse_args()

    os.environ.update(
        OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1",
    )
    sys.path.insert(0, str(args.source.resolve()))
    import numpy as np
    from benchmark import write_csv
    from common import random_state
    from jetson_benchmark import check_methods, clear_cache_candidate, instance_info

    args.any_host = args.functional_check
    env = instance_info(args)
    env["experiment_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    env["boot_id"] = ""
    boot = Path("/proc/sys/kernel/random/boot_id")
    if boot.is_file():
        env["boot_id"] = boot.read_text().strip()
    env["scratch_bytes"] = 32 * (1 << 20)
    env["conditions"] = CONDITIONS
    env["cases"] = cases = ((10, 4, 8), (10, 1, 5)) if args.functional_check else CASES
    methods = {"staged": make_fusion(False), "expanded": make_fusion(True)}
    scratch = np.ones(env["scratch_bytes"], dtype=np.uint8)
    clear_cache_candidate(scratch)
    if args.pmu_repeats and not args.functional_check:
        from jetson_pmu import EVENT_GROUPS, arm_event_groups, measure
        hardware_groups = {"core": EVENT_GROUPS["core"]}
        hardware_groups.update(
            (name, group) for name, group in arm_event_groups().items()
            if group and name != "arm_branch"
        )
    else:
        hardware_groups = {}
    args.output.mkdir(parents=True)
    (args.output / "environment.json").write_text(json.dumps(env, default=str, indent=2))

    timings, counts = [], []
    for n, q1, q2 in cases:
        print(f"n={n}, targets=({q1},{q2})", flush=True)
        source = random_state(n, args.seed)
        state = np.empty_like(source)
        errors = check_methods(source, n, q1, q2, methods, args.seed)
        identity = dict(n=n, q1=q1, q2=q2, seed=args.seed, state_bytes=source.nbytes)
        order_seed = args.seed * 100 + q1
        for repeat, position, formula, policy in ordered_trials(args.repeats, order_seed):
            np.copyto(state, source)
            if policy == "after_scrub":
                clear_cache_candidate(scratch)
            start = time.perf_counter_ns()
            methods[formula](state, q1, q2)
            end = time.perf_counter_ns()
            timings.append(dict(
                **identity, repeat=repeat, position=position, formula=formula,
                cache_policy=policy, start_ns=start, end_ns=end,
                elapsed_ns=end - start, max_sample_error=errors[formula],
            ))
        write_csv(args.output / "timings.csv", timings)
        for group, events in hardware_groups.items():
            for repeat, position, formula, policy in ordered_trials(args.pmu_repeats, order_seed):
                np.copyto(state, source)
                if policy == "after_scrub":
                    clear_cache_candidate(scratch)
                kernel = methods[formula]
                captures = measure(events, lambda: kernel(state, q1, q2))
                for name, capture in captures.items():
                    event_type, config = events[name]
                    counts.append(dict(
                        **identity, repeat=repeat, position=position, formula=formula,
                        cache_policy=policy, event_group=group, event=name,
                        event_type=event_type, event_config=hex(config),
                        status=capture["status"], count=capture.get("count", ""),
                        enabled_ns=capture.get("enabled_ns", ""),
                        running_ns=capture.get("running_ns", ""),
                    ))
        if counts:
            write_csv(args.output / "pmu.csv", counts)


if __name__ == "__main__":
    main()
