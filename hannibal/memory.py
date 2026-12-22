"""When memory runs short, compress what isn't used, so more games fit.

StarCraft II holds about 1.05 GB and touches a quarter of it while it plays. Nearly half of it
is zeros, which cost nothing in compressed swap (zram), and the rest shrinks to a third. Pushing
out what the kernel has seen unused for longest didn't slow games down (22 December 2026).

This uses the memory.reclaim file of the control group, which belongs to the user in a
service that `systemd-run --user` starts. Anywhere else nothing happens.
"""

from __future__ import annotations

import re
from pathlib import Path

# A game's memory settles in its first minute. About this much of it is never used again.
PUSH_AFTER_SECONDS, PUSH_MB = 60, 600
SHORT_MB = 5000             # with more than this available there is no need
KEEP_FREE_ZRAM_MB = 1000    # what doesn't fit in zram would be written to a disk


def _own_group() -> Path | None:
    try:
        path = Path("/proc/self/cgroup").read_text().strip().rpartition("::")[2]
    except OSError:
        return None
    group = Path("/sys/fs/cgroup") / path.lstrip("/")
    # Only a service of our own: a terminal's group holds other programs too.
    return group if group.name.endswith(".service") and (group / "memory.reclaim").exists() else None


def available_mb() -> float:
    found = re.search(r"MemAvailable:\s+(\d+) kB", Path("/proc/meminfo").read_text())
    return int(found[1]) / 1024 if found else 0.0


def free_zram_mb(swaps: str | None = None) -> float:
    lines = (Path("/proc/swaps").read_text() if swaps is None else swaps).splitlines()[1:]
    used = [line.split() for line in lines if line.startswith("/dev/zram")]
    return sum(int(size) - int(taken) for _, _, size, taken, *_ in used) / 1024


def push_unused(megabytes: int) -> bool:
    """Push out up to this much of the longest unused memory of this service's processes, if
    memory is short and zram has the room. It takes about 10 s a GB, of one core: call it
    in a thread. Returns whether it did."""
    group = _own_group()
    if group is None or available_mb() > SHORT_MB or free_zram_mb() < megabytes + KEEP_FREE_ZRAM_MB:
        return False
    try:
        (group / "memory.reclaim").write_text(f"{megabytes}M")
    except OSError:             # less than that was unused, which is fine, or it isn't allowed
        pass
    return True
