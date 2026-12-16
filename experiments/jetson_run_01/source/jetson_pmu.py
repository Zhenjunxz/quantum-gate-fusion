"""Read per-thread Linux perf counters over an in-process measurement window."""

from contextlib import contextmanager
import ctypes
import fcntl
import os
from pathlib import Path
import platform
import struct


# Linux UAPI (perf_event.h). Generic cache events retain the kernel's names.
HW, SW, CACHE = 0, 1, 3
EVENT_GROUPS = {
    "core": {"cycles": (HW, 0), "instructions": (HW, 1)},
    "cache_generic": {"cache_references": (HW, 2), "cache_misses": (HW, 3)},
    "branches": {"branches": (HW, 4), "branch_misses": (HW, 5)},
    "frontend": {"frontend_stalls": (HW, 7), "backend_stalls": (HW, 8)},
    "l1d": {"l1d_loads": (CACHE, 0), "l1d_load_misses": (CACHE, 1 << 16)},
    "llc": {"llc_loads": (CACHE, 2), "llc_load_misses": (CACHE, 2 | (1 << 16))},
    "dtlb": {"dtlb_loads": (CACHE, 3), "dtlb_load_misses": (CACHE, 3 | (1 << 16))},
    "os": {"task_clock_ns": (SW, 1), "page_faults": (SW, 2),
           "context_switches": (SW, 3), "cpu_migrations": (SW, 4)},
}
RESET, ENABLE, DISABLE = 0x2403, 0x2400, 0x2401


def arm_event_groups():
    pmu = Path("/sys/bus/event_source/devices/armv8_cortex_a78")
    if not (pmu / "type").is_file():
        return {}
    event_type = int((pmu / "type").read_text())
    codes = {
        "arm_l1_l2": ("l1d_cache_refill", "l2d_cache_refill"),
        "arm_l3": ("l3d_cache_refill", "ll_cache_rd"),
        "arm_memory_path": ("bus_access", "mem_access"),
        "arm_memory_stall": ("stall_backend_mem", "dtlb_walk"),
        "arm_branch": ("br_retired", "br_mis_pred_retired"),
    }
    return {
        group: {
            name: (
                event_type,
                int((pmu / "events" / name).read_text().strip().split("event=")[1], 0),
            )
            for name in names if (pmu / "events" / name).is_file()
        }
        for group, names in codes.items()
    }


def open_event(event_type, config, leader):
    syscall_nr = {"aarch64": 241, "x86_64": 298}[platform.machine()]
    attr = ctypes.create_string_buffer(64)
    # Disabled group leader, user-space hardware events, enabled/running time.
    flags = int(leader == -1) | ((1 << 5) | (1 << 6) if event_type != SW else 0)
    struct.pack_into("=IIQQQQQ", attr, 0, event_type, len(attr), config, 0, 0, 3, flags)
    syscall = ctypes.CDLL(None, use_errno=True).syscall
    syscall.restype = ctypes.c_long
    fd = syscall(syscall_nr, ctypes.byref(attr), 0, -1, leader, 8)
    if fd < 0:
        err = ctypes.get_errno()
        raise OSError(err, os.strerror(err))
    return fd


@contextmanager
def counters(events):
    fds, status = {}, {}
    leader = -1
    try:
        for name, (event_type, config) in events.items():
            try:
                fd = open_event(event_type, config, leader)
            except (OSError, KeyError) as exc:
                status[name] = {"status": str(exc)}
                continue
            fds[name] = fd
            if leader == -1:
                leader = fd
        yield fds, status
    finally:
        for fd in reversed(list(fds.values())):
            os.close(fd)


def measure(events, work):
    with counters(events) as (fds, result):
        if not fds:
            return result
        leader = next(iter(fds.values()))
        try:
            fcntl.ioctl(leader, RESET, 1)
            fcntl.ioctl(leader, ENABLE, 1)
            try:
                work()
            finally:
                fcntl.ioctl(leader, DISABLE, 1)
            for name, fd in fds.items():
                value, enabled, running = struct.unpack("=QQQ", os.read(fd, 24))
                result[name] = {
                    "count": value, "enabled_ns": enabled, "running_ns": running,
                    "status": "ok" if enabled and running / enabled >= 0.99 else "low_coverage",
                }
        except (OSError, struct.error) as exc:
            for name in fds:
                result.setdefault(name, {"status": str(exc)})
        return result
