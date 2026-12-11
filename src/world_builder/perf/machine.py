"""
What a machine is, for a result file's header: CPU, cores, memory, GPU and
driver, operating system, versions, and the code's commit.
"""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from world_builder.perf.affinity import core_of


def _cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _memory_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return round(int(line.split()[1]) / 1024**2, 1)
    except (OSError, ValueError):
        pass
    return None


def _git(*args: str) -> str | None:
    root = Path(__file__).resolve().parents[3]
    try:
        out = subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def describe(gsg: Any = None) -> dict[str, Any]:
    """:param gsg: Panda's GraphicsStateGuardian, for the GPU (None: none)
    :returns: the machine as plain data (JSON-ready)"""
    from panda3d.core import PandaSystem

    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else []
    all_cpus = range(os.cpu_count() or 0)
    places = {core_of(cpu) for cpu in all_cpus} - {None}
    used = {core_of(cpu) for cpu in cpus} - {None}
    info: dict[str, Any] = {
        "host": platform.node(),
        "os": platform.platform(),
        "cpu": _cpu_model(),
        "logical_cpus": os.cpu_count(),
        "physical_cores": len(places) or None,
        "affinity": cpus,
        "cores_used": len(used) or len(cpus) or None,
        "memory_gb": _memory_gb(),
        "python": sys.version.split()[0],
        "panda3d": PandaSystem.get_version_string(),
        "commit": _git("rev-parse", "--short", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(_git("status", "--porcelain", "--untracked-files=no")),
    }
    if gsg is not None:
        info["gpu"] = {
            "vendor": gsg.get_driver_vendor(),
            "renderer": gsg.get_driver_renderer(),
            "version": gsg.get_driver_version(),
        }
    return info
