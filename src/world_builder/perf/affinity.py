"""
Run on fewer cores: one logical CPU per physical core, as a smaller CPU has.

A restriction only (``os.sched_setaffinity``, no privileges): nothing else is
loaded. Pin before the world is built: its worker pool sizes itself from the
CPUs the process may use (:func:`world_builder.terrain.workers.default_workers`)
and its processes inherit the restriction.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterable
from pathlib import Path

LOGGER = logging.getLogger(__name__)

#: Where Linux describes each CPU's place.
SYSFS_CPUS = Path("/sys/devices/system/cpu")


def core_of(cpu: int, root: Path = SYSFS_CPUS) -> tuple[str, str] | None:
    """:returns: (package, core) a logical CPU belongs to; None if unknown"""
    topology = root / f"cpu{cpu}" / "topology"
    try:
        package = (topology / "physical_package_id").read_text().strip()
        core = (topology / "core_id").read_text().strip()
    except OSError:
        return None
    return package, core


def one_per_core(cpus: Iterable[int], cores: int, root: Path = SYSFS_CPUS) -> list[int]:
    """Pick *cores* logical CPUs on distinct physical cores, lowest first.

    :param cpus: the logical CPUs to choose from
    :param cores: how many to pick
    :returns: the CPUs (fewer if there are not that many cores; any CPUs
        where the topology is unknown)
    """
    picked: list[int] = []
    seen: set[tuple[str, str]] = set()
    for cpu in sorted(cpus):
        place = core_of(cpu, root)
        if place is None:
            place = ("?", str(cpu))
        if place in seen:
            continue
        seen.add(place)
        picked.append(cpu)
        if len(picked) == cores:
            break
    return picked


def pin_physical_cores(cores: int) -> list[int] | None:
    """Restrict this process (and the processes it starts) to *cores*
    physical cores, one logical CPU each.

    :returns: the CPUs it now runs on; None where affinity cannot be set
    """
    if not hasattr(os, "sched_setaffinity"):
        LOGGER.warning("this platform cannot pin cores: running on all of them")
        return None
    picked = one_per_core(os.sched_getaffinity(0), cores)
    if len(picked) < cores:
        LOGGER.warning(f"only {len(picked)} physical cores to pin, not {cores}")
    os.sched_setaffinity(0, picked)
    return picked
