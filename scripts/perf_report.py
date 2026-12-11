"""
Read what ``perf_sweep.py`` measured: a markdown report on stdout.

    python scripts/perf_report.py perf-host-date.jsonl
    python scripts/perf_report.py ours.jsonl theirs.jsonl      # two machines
    python scripts/perf_report.py FILE --profile gtx1070 --md report.md

Budgets: the target is a GTX 1060-class GPU and a 4-core CPU at 1920x1080,
60 frames a second, with the MID preset: 16.7 ms of GPU and of main-thread
CPU a frame. On a faster machine the same work takes less, so its budgets
are smaller (:data:`PROFILES`; the profile is told from the file's GPU, or
named). Two files give the measured ratio between the machines, per part:
the profiles' ratios to check.

The report: each preset in each flight against the budgets; the loading
(its longest frames and what they spent); where MID's frame goes; what each
knob saves or costs from MID (the levers); the spikes and their causes.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

#: The file format read.
FORMAT = 1
#: The frame the target holds, ms (60 frames a second).
TARGET_MS = 1000.0 / 60.0
#: Times longer a loading frame may take than a flight's.
LOAD_TOLERANCE = 2.0


@dataclass(frozen=True)
class Profile:
    """A machine's budgets: the target's frame over how much faster it is.

    :ivar gpu_speed: GPU work done in the target's time, in units of the
        target's (a GTX 1060)
    :ivar cpu_speed: the same for the main thread (a 4-core of the 1060's
        days)
    """

    name: str
    gpu_speed: float
    cpu_speed: float

    @property
    def gpu_ms(self) -> float:
        return TARGET_MS / self.gpu_speed

    @property
    def cpu_ms(self) -> float:
        return TARGET_MS / self.cpu_speed


#: From public benchmarks, a 1070 does ~1.35x a 1060's shading and a 6700K
#: core ~1.25x an i5-6500's. The 3070's are the 1070's times the ratios the
#: two-file report measured (MID, median over the flights: GPU 2.89x, CPU
#: 1.82x on the first build; 2.68x, 1.72x once MID drew at FSR 1's quality
#: scale, these; first guessed 3x and 1.75x a 1060's).
PROFILES = {
    "target": Profile("target", 1.0, 1.0),
    "rtx3070": Profile("rtx3070", 3.6, 2.15),
    "gtx1070": Profile("gtx1070", 1.35, 1.25),
}


# ── reading ─────────────────────────────────────────────────────────────────


@dataclass
class Run:
    """One result file."""

    path: Path
    header: dict
    records: list[dict]

    @property
    def machine(self) -> dict:
        """The machine as a session saw it (with its GPU), else as the
        header did."""
        for r in self.records:
            if r.get("kind") == "session":
                return r["machine"]
        return self.header.get("machine", {})

    @property
    def gpu(self) -> str:
        return (self.machine.get("gpu") or {}).get("renderer") or "?"

    def flights(self) -> list[dict]:
        return [r for r in self.records if r.get("kind") == "flight"]

    def loads(self) -> list[dict]:
        return [r for r in self.records if r.get("kind") == "load"]

    def typical(self, level: str, env: str) -> dict | None:
        """:returns: the preset's typical flight: its median by wall time
        (a preset flown again as a control drifts: the first is not the
        typical one)"""
        same = [
            r
            for r in self.flights()
            if r["level"] == level and r["knob"] is None and r["env"] == env
        ]
        if not same:
            return None
        same.sort(key=lambda r: series(r, "wall") or 0.0)
        return same[len(same) // 2]

    def controls(self, record: dict) -> list[dict]:
        """:returns: what a knob's flight is compared with: the preset's
        flights in the same launch (the first and its controls) last before
        it and first after it, else the nearest in the file"""
        flights = self.flights()
        index = next(i for i, r in enumerate(flights) if r is record)
        same = [
            (i, r)
            for i, r in enumerate(flights)
            if r["knob"] is None
            and r["level"] == record["level"]
            and r["env"] == record["env"]
        ]
        if not same:
            return []
        before = [r for i, r in same if i < index]
        after = [r for i, r in same if i > index]
        if record.get("restart"):
            # Its own launch, flown fresh: the preset's first flight is too
            # (the controls later in the session drift as its caches fill)
            return [same[0][1]]
        return before[-1:] + after[:1] or [same[0][1]]


def read(path: Path) -> Run:
    """:returns: a result file (its header, then its records; a line cut by
    a stop is skipped)"""
    header: dict = {}
    records = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("kind") == "header":
            header = record
        else:
            records.append(record)
    if header.get("format", FORMAT) != FORMAT:
        raise SystemExit(f"{path}: format {header.get('format')}, not {FORMAT}")
    return Run(path, header, records)


def guess_profile(run: Run) -> Profile:
    """:returns: the profile the file's GPU is (the target's if unknown)"""
    gpu = run.gpu.lower()
    for key, name in (("3070", "rtx3070"), ("1070", "gtx1070")):
        if key in gpu:
            return PROFILES[name]
    return PROFILES["target"]


def series(record: dict, name: str, stat: str = "median") -> float | None:
    """:returns: a statistic of one of a record's series (None if absent)"""
    found = (record.get("summary") or {}).get(name)
    return None if not found else found.get(stat)


def gpu_ms(record: dict, stat: str = "median") -> float | None:
    """:returns: the GPU's busy time (its passes), else its frame span"""
    busy = series(record, "gpu_busy", stat)
    return busy if busy is not None else series(record, "gpu", stat)


# ── formatting ──────────────────────────────────────────────────────────────


def _ms(value: float | None, digits: int = 2) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _signed(value: float | None) -> str:
    return "-" if value is None else f"{value:+.2f}"


def _table(head: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return out


def _verdict(record: dict, profile: Profile) -> str:
    """✓ when the GPU and the main thread hold their budgets on 95 % of
    frames, else what fails."""
    failing = []
    gpu = gpu_ms(record, "p95")
    cpu = series(record, "cpu", "p95")
    if gpu is not None and gpu > profile.gpu_ms:
        failing.append("GPU")
    if cpu is not None and cpu > profile.cpu_ms:
        failing.append("CPU")
    return "✗ " + "+".join(failing) if failing else "✓"


# ── sections ────────────────────────────────────────────────────────────────


def section_header(run: Run, profile: Profile) -> list[str]:
    machine = run.machine
    flights = run.flights()
    width, height = run.header.get("size", ["?", "?"])
    return [
        f"# Performance sweep: {run.path.name}",
        "",
        f"- Machine: {machine.get('cpu', '?')}, {run.gpu}"
        f" ({machine.get('gpu', {}).get('version', '?')}),"
        f" {run.header.get('cpus') or 'all'} cores used",
        f"- Code: {machine.get('commit', '?')} on {machine.get('branch', '?')}"
        f"{' (uncommitted changes)' if machine.get('dirty') else ''},"
        f" {run.header.get('time', '?')}",
        f"- {len(flights)} flights, {len(run.loads())} loads, {width}x{height}",
        f"- Budgets ({profile.name}): GPU {profile.gpu_ms:.1f} ms,"
        f" main thread {profile.cpu_ms:.1f} ms a frame (95 % of frames)",
        "",
    ]


def section_presets(run: Run, profile: Profile) -> list[str]:
    rows = []
    keys = dict.fromkeys(
        (r["level"], r["env"]) for r in run.flights() if r["knob"] is None
    )
    for level, env in keys:
        r = run.typical(level, env)
        rows.append(
            [
                r["level"],
                r["env"],
                _ms(series(r, "wall")),
                _ms(series(r, "wall", "p99")),
                _ms(gpu_ms(r)),
                _ms(gpu_ms(r, "p95")),
                _ms(series(r, "cpu")),
                _ms(series(r, "cpu", "p95")),
                str((r["summary"].get("spikes") or {}).get("count", "-")),
                _verdict(r, profile),
            ]
        )
    order = {"low": 0, "mid": 1, "high": 2, "ultra": 3}
    rows.sort(key=lambda row: (order.get(row[0], 9), row[1]))
    return [
        "## Presets",
        "",
        "Milliseconds a frame: wall (frame to frame), GPU (its passes),"
        " main-thread CPU. ✓: GPU and CPU p95 within budget. A preset flown"
        " several times (MID's controls): its median flight.",
        "",
        *_table(
            [
                "preset",
                "flight",
                "wall",
                "wall p99",
                "GPU",
                "GPU p95",
                "CPU",
                "CPU p95",
                "spikes",
                "",
            ],
            rows,
        ),
        "",
    ]


def section_loads(run: Run, profile: Profile) -> list[str]:
    limit = profile.cpu_ms * LOAD_TOLERANCE
    out = [
        "## Loading",
        "",
        f"Launch to ready. Long: a frame over {limit:.0f} ms"
        f" ({LOAD_TOLERANCE:g}x the CPU budget).",
        "",
    ]
    rows = []
    for r in run.loads():
        name = r["level"] + (f" {r['knob']}={r['value']}" if r["knob"] else "")
        long = [f for f in r.get("long_frames", []) if f["wall"] > limit]
        rows.append(
            [
                name,
                _ms(r.get("built_s"), 1),
                _ms(r.get("ready_s"), 1),
                "yes" if r.get("ready") else "**no**",
                _ms(series(r, "wall", "max"), 0),
                str(len(long))
                + ("+" if len(long) == len(r.get("long_frames", [])) else ""),
            ]
        )
    out += _table(["launch", "built s", "ready s", "ready", "worst ms", "long"], rows)
    out.append("")
    for r in run.loads():
        if r["knob"] is not None:
            continue
        out.append(f"Longest {r['level']} loading frames:")
        out.append("")
        for f in r.get("long_frames", [])[:6]:
            parts = ", ".join(f"{k} {v:.0f}" for k, v in list(f["spans"].items())[:3])
            passes = ", ".join(
                f"{k.split(':')[0]} {v:.0f}" for k, v in list(f["passes"].items())[:2]
            )
            out.append(
                f"- frame {f['index']}: {f['wall']:.0f} ms (CPU {f['cpu']:.0f},"
                f" GPU {_ms(f['gpu'], 0)}): {parts}; GPU {passes}"
            )
        out.append("")
    return out


def section_breakdown(run: Run, level: str = "mid") -> list[str]:
    envs = list(
        dict.fromkeys(
            r["env"] for r in run.flights() if r["level"] == level and r["knob"] is None
        )
    )
    if not envs:
        return []
    spans: dict[str, dict[str, float]] = defaultdict(dict)
    passes: dict[str, dict[str, float]] = defaultdict(dict)
    for env in envs:
        r = run.typical(level, env)
        for name, s in (r["summary"].get("spans") or {}).items():
            spans[name][env] = s["mean"]
        for name, s in (r["summary"].get("passes") or {}).items():
            passes[name.split(":")[0]][env] = (
                passes[name.split(":")[0]].get(env, 0.0) + s["mean"]
            )

    def rows(table: dict[str, dict[str, float]]) -> list[list[str]]:
        ordered = sorted(table, key=lambda n: -max(table[n].values()))
        return [
            [name] + [_ms(table[name].get(env)) for env in envs]
            for name in ordered
            if max(table[name].values()) >= 0.05
        ]

    return [
        f"## Where the {level.upper()} frame goes",
        "",
        "Mean milliseconds a frame, per flight.",
        "",
        "Main thread:",
        "",
        *_table(["part", *envs], rows(spans)),
        "",
        "GPU:",
        "",
        *_table(["pass", *envs], rows(passes)),
        "",
    ]


def knob_deltas(run: Run, base: str = "mid") -> list[dict[str, Any]]:
    """:returns: per knob change from *base*: the change of GPU, CPU and
    p99 wall time in each flight, and their mean"""
    changes: dict[tuple, dict[str, dict[str, float]]] = defaultdict(dict)
    for r in run.flights():
        if r["knob"] is None or r["level"] != base:
            continue
        refs = run.controls(r)
        if not refs:
            continue
        delta = {}
        for name, read in (
            ("gpu", gpu_ms),
            ("cpu", lambda x: series(x, "cpu")),
            ("p99", lambda x: series(x, "wall", "p99")),
        ):
            value = read(r)
            ref_values = [v for v in map(read, refs) if v is not None]
            if value is not None and ref_values:
                delta[name] = value - statistics.fmean(ref_values)
        changes[(r["knob"], json.dumps(r["value"]))][r["env"]] = delta
    out = []
    for (knob, value), per_env in changes.items():
        mean = {
            name: statistics.fmean(d[name] for d in per_env.values() if name in d)
            for name in ("gpu", "cpu", "p99")
            if any(name in d for d in per_env.values())
        }
        out.append(
            {"knob": knob, "value": json.loads(value), "envs": per_env, "mean": mean}
        )
    return out


def noise(run: Run, base: str = "mid") -> dict[str, dict[str, float]]:
    """:returns: per flight, how much the preset's own flights (the first
    and its controls) spread: max - min of their median GPU, median CPU and
    p99 wall, and how many there were (``n``)"""
    out = {}
    for env in sorted({r["env"] for r in run.flights()}):
        same = [
            r
            for r in run.flights()
            if r["knob"] is None and r["level"] == base and r["env"] == env
        ]
        if len(same) < 2:
            continue
        spread: dict[str, float] = {"n": len(same)}
        for name, read in (
            ("gpu", gpu_ms),
            ("cpu", lambda x: series(x, "cpu")),
            ("p99", lambda x: series(x, "wall", "p99")),
        ):
            values = [v for v in map(read, same) if v is not None]
            if len(values) >= 2:
                spread[name] = max(values) - min(values)
        out[env] = spread
    return out


def section_levers(run: Run, base: str = "mid", top: int = 25) -> list[str]:
    deltas = knob_deltas(run, base)
    if not deltas:
        return []
    spread = noise(run, base)
    noise_lines = []
    if spread:
        noise_lines = [
            f"Noise: the {base.upper()} flight flown again between the knobs"
            " (each knob is compared with those flown just before and after"
            " it); a change smaller than its flight's spread is noise.",
            "",
            *_table(
                ["flight", "flights", "GPU spread", "CPU spread", "wall p99 spread"],
                [
                    [
                        env,
                        str(int(d["n"])),
                        _ms(d.get("gpu")),
                        _ms(d.get("cpu")),
                        _ms(d.get("p99")),
                    ]
                    for env, d in spread.items()
                ],
            ),
            "",
        ]

    def cost(item: dict) -> float:
        return item["mean"].get("gpu", 0.0) + item["mean"].get("cpu", 0.0)

    def row(item: dict) -> list[str]:
        worst = max(
            item["envs"].items(),
            key=lambda kv: abs(kv[1].get("gpu", 0.0)) + abs(kv[1].get("cpu", 0.0)),
        )
        return [
            item["knob"],
            json.dumps(item["value"]),
            _signed(item["mean"].get("gpu")),
            _signed(item["mean"].get("cpu")),
            _signed(item["mean"].get("p99")),
            f"{worst[0]} {_signed(worst[1].get('gpu'))}"
            f" / {_signed(worst[1].get('cpu'))}",
        ]

    head = ["knob", "value", "GPU", "CPU", "wall p99", "most in (GPU / CPU)"]
    savers = sorted((d for d in deltas if cost(d) < 0), key=cost)[:top]
    spenders = sorted((d for d in deltas if cost(d) > 0), key=cost, reverse=True)[:top]
    return [
        f"## Levers: one knob changed from {base.upper()}",
        "",
        "Change of milliseconds a frame (median GPU, median CPU, p99 wall),"
        " averaged over the flights the knob was flown in; negative is cheaper.",
        "",
        *noise_lines,
        "Cheapest first:",
        "",
        *_table(head, [row(d) for d in savers]),
        "",
        "Dearest first:",
        "",
        *_table(head, [row(d) for d in spenders]),
        "",
    ]


def section_spikes(run: Run, level: str = "mid") -> list[str]:
    causes: dict[str, list[float]] = defaultdict(list)
    rows = []
    for env in sorted({r["env"] for r in run.flights()}):
        r = run.typical(level, env)
        if r is None:
            continue
        spikes = r["summary"].get("spikes") or {}
        for frame in spikes.get("worst", []):
            for cause, excess in frame["over"].items():
                causes[cause].append(excess)
        rows.append(
            [
                env,
                str(spikes.get("count", 0)),
                _ms(spikes.get("threshold")),
                _ms(series(r, "wall", "max"), 1),
                str(r["summary"].get("frames", 0)),
            ]
        )
    top = sorted(causes.items(), key=lambda kv: -sum(kv[1]))[:12]
    return [
        f"## Spikes at {level.upper()}",
        "",
        "Frames over 1.5x the flight's median wall time, and what the worst"
        " of them spent beyond the median frame.",
        "",
        *_table(["flight", "spikes", "threshold ms", "worst ms", "frames"], rows),
        "",
        *_table(
            ["cause", "frames", "total excess ms", "largest ms"],
            [[c, str(len(v)), f"{sum(v):.1f}", f"{max(v):.1f}"] for c, v in top],
        ),
        "",
    ]


def section_compare(a: Run, b: Run, pa: Profile, pb: Profile) -> list[str]:
    """The second machine's times over the first's, MID's flights."""
    gpu_ratios, cpu_ratios = [], []
    rows = []
    passes: dict[str, list[float]] = defaultdict(list)
    envs = dict.fromkeys(
        r["env"] for r in b.flights() if r["knob"] is None and r["level"] == "mid"
    )
    for env in envs:
        r = b.typical("mid", env)
        ref = a.typical("mid", env)
        if ref is None:
            continue
        g = (gpu_ms(r) or 0) / (gpu_ms(ref) or float("nan"))
        c = (series(r, "cpu") or 0) / (series(ref, "cpu") or float("nan"))
        gpu_ratios.append(g)
        cpu_ratios.append(c)
        rows.append([r["env"], f"{g:.2f}", f"{c:.2f}"])
        for name, s in (r["summary"].get("passes") or {}).items():
            other = (ref["summary"].get("passes") or {}).get(name)
            if other and other["mean"] > 0.05:
                passes[name.split(":")[0]].append(s["mean"] / other["mean"])
    if not rows:
        return []
    g = statistics.median(gpu_ratios)
    c = statistics.median(cpu_ratios)
    return [
        f"## {b.gpu} against {a.gpu}",
        "",
        f"Times on {b.path.name} over {a.path.name}, MID.",
        "",
        *_table(["flight", "GPU ratio", "CPU ratio"], rows),
        "",
        *_table(
            ["GPU pass", "ratio (median over flights)"],
            [
                [name, f"{statistics.median(v):.2f}"]
                for name, v in sorted(
                    passes.items(), key=lambda kv: -statistics.median(kv[1])
                )
            ],
        ),
        "",
        f"Assumed: {pb.name} does {pb.gpu_speed:g}x the target's GPU work and"
        f" {pb.cpu_speed:g}x its CPU work; measured, {a.path.name}'s machine"
        f" is {g:.2f}x / {c:.2f}x faster than it. So its profile should be"
        f" GPU {pb.gpu_speed * g:.2f}, CPU {pb.cpu_speed * c:.2f}"
        f" (assumed {pa.gpu_speed:g}, {pa.cpu_speed:g}).",
        "",
    ]


def report(runs: list[Run], profiles: list[Profile]) -> str:
    out: list[str] = []
    for run, profile in zip(runs, profiles):
        out += section_header(run, profile)
        out += section_presets(run, profile)
        out += section_loads(run, profile)
        out += section_breakdown(run)
        out += section_levers(run)
        out += section_spikes(run)
    if len(runs) == 2:
        out += section_compare(runs[0], runs[1], profiles[0], profiles[1])
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("files", nargs="+", help="one or two result files")
    parser.add_argument(
        "--profile",
        action="append",
        choices=sorted(PROFILES),
        help="each file's budgets, in order (default: told from its GPU)",
    )
    parser.add_argument("--md", default=None, help="also write the report here")
    args = parser.parse_args(argv)
    if len(args.files) > 2:
        parser.error("one or two files")
    runs = [read(Path(f)) for f in args.files]
    named = args.profile or []
    profiles = [
        PROFILES[named[i]] if i < len(named) else guess_profile(run)
        for i, run in enumerate(runs)
    ]
    text = report(runs, profiles)
    print(text)
    if args.md:
        Path(args.md).write_text(text)


if __name__ == "__main__":
    main()
