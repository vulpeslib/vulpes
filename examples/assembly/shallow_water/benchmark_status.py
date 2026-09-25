#!/usr/bin/env python3
"""Status and sync for swe_main benchmark output.

Reads <output root>/<config>/ folders written by benchmark_swe.py: a
benchmark_manifest.csv per config, run logs and parameter jsons under each
mesh_set, and one output folder or convergence csv per run, named with an
8-hex hash unique to that run's settings.

    benchmark_status.py [ROOT] [--configs DIR]      status report (default)
    benchmark_status.py sync SRC DST [config ...] [--configs DIR] [--dry-run]
    benchmark_status.py list ROOT [config ...]       paths a sync would copy

SRC/DST are HOST:PATH or a local path; a remote SRC is read with one
`ssh HOST python3 - list ...` call, this script's own source piped in, so
nothing needs to be installed there. --configs DIR is the sweep config json
directory, used for "planned" counts and the README; omit it for "?".

Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

QSTAT = "/opt/pbs/bin/qstat"
RUNNING_WINDOW_S = 30 * 60

HASH_RE = re.compile(r"_id([0-9a-f]{8})")
LEVEL_RE = re.compile(r">>> Processing mesh level (\d+) / (\d+)")
SINGLE_LEVEL_RE = re.compile(r"mesh_kind=\S+, level=(\d+)")
CONVERGENCE_LEVELS_RE = re.compile(r"convergence over (\d+) levels")
FINAL_TIME_RE = re.compile(r"Final time:\s*([0-9.eE+-]+)")
SNAP_ROW_RE = re.compile(r"^\s*(\d+)\s+([0-9]+\.[0-9]+e[+-][0-9]+)\s")


# --- manifest / log helpers, shared by report, sync and list ----------------

def list_config_dirs(root: Path) -> list[Path]:
    if not root.is_dir():
        return []
    return sorted(p for p in root.iterdir()
                  if p.is_dir() and not p.name.startswith("_") and p.name != "logs")


def has_manifest(d: Path) -> bool:
    return (d / "benchmark_manifest.csv").is_file()


def has_build_info(d: Path) -> bool:
    return (d / "BUILD_INFO").is_file()


def read_manifest_last_rows(manifest_path: Path) -> dict[str, dict]:
    """Last row per run_id (the manifest is append-only, in run order)."""
    rows: dict[str, dict] = {}
    if not manifest_path.is_file():
        return rows
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            if row.get("run_id"):
                rows[row["run_id"]] = row
    return rows


def hash_from_log(log_path: Path) -> str | None:
    """Run hash from 'Saved parameters to', else 'Convergence table saved to'."""
    fallback = None
    try:
        with open(log_path, errors="replace") as f:
            for line in f:
                if "Saved parameters to" in line:
                    m = HASH_RE.search(line)
                    return m.group(1) if m else None
                if fallback is None and "Convergence table saved to" in line:
                    fallback = line
    except OSError:
        return None
    m = HASH_RE.search(fallback) if fallback else None
    return m.group(1) if m else None


def diverged_levels(log_path: Path) -> list[tuple[int, str]]:
    """[(level, warning), ...]: a 'Run diverged;' line paired with the last
    'WARNING:' line before it (cause varies: enstrophy blow-up, a
    non-finite solution, ...). Such a run still exits 0 and lands in the
    manifest as OK, so this is the only record it stopped early. level is
    from the last 'Processing mesh level' line (a convergence sweep), or,
    absent that, from the run's own startup line (a single-level run)."""
    out, cur, warning = [], None, ""
    try:
        with open(log_path, errors="replace") as f:
            for line in f:
                m = LEVEL_RE.search(line)
                if m:
                    cur = int(m.group(1))
                    continue
                if cur is None:
                    m = SINGLE_LEVEL_RE.search(line)
                    if m:
                        cur = int(m.group(1))
                        continue
                s = line.strip()
                if s.startswith("WARNING:"):
                    warning = s
                elif s.startswith("Run diverged;"):
                    out.append((cur if cur is not None else 0, warning))
    except OSError:
        pass
    return out


def diverged_runs(config_dir: Path) -> list[tuple[str, str, list[int], str]]:
    """(run_id, mesh_set, levels, first WARNING line) per diverged OK run."""
    rows = read_manifest_last_rows(config_dir / "benchmark_manifest.csv")
    out = []
    for run_id, row in sorted(rows.items()):
        if row.get("status") != "OK":
            continue
        mesh_set = row.get("mesh_set", "")
        log_path = config_dir / mesh_set / "logs" / f"{run_id}.log"
        if not log_path.is_file():
            continue
        entries = diverged_levels(log_path)
        if entries:
            out.append((run_id, mesh_set, sorted({lvl for lvl, _ in entries}), entries[0][1]))
    return out


def format_int_ranges(values) -> str:
    """[1,2,3,4] -> '1-4'; [2,4] -> '2, 4'."""
    values = sorted({int(v) for v in values})
    if not values:
        return ""
    groups = []
    start = prev = values[0]
    for v in values[1:]:
        if v == prev + 1:
            prev = v
            continue
        groups.append((start, prev))
        start = prev = v
    groups.append((start, prev))
    return ", ".join(str(a) if a == b else f"{a}-{b}" for a, b in groups)


def parse_build_info(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, _, v = line.partition("=")
                info[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return info


def read_sweep_config(configs_dir, name: str) -> dict | None:
    if not configs_dir:
        return None
    path = Path(configs_dir) / f"{name}.json"
    if not path.is_file():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def find_harness(configs_dir) -> Path | None:
    """benchmark_swe.py next to this script (the normal case), or, when run
    with no real file path (piped into `python3 -`), at the path its own
    config jsons already assume: ../../examples/assembly/shallow_water/
    relative to --configs DIR, the same convention their base_json uses."""
    candidates = []
    try:
        candidates.append(Path(__file__).resolve().parent / "benchmark_swe.py")
    except NameError:
        pass
    if configs_dir:
        candidates.append(Path(configs_dir).resolve().parent.parent /
                           "examples/assembly/shallow_water/benchmark_swe.py")
    return next((c for c in candidates if c.is_file()), None)


def planned_count(configs_dir, name: str) -> int | None:
    """Count of [dry-run] lines from benchmark_swe.py --dry-run --no-resume,
    run into a throwaway --output-root (it still writes small per-run json
    files even in dry-run)."""
    cfg_path = Path(configs_dir) / f"{name}.json" if configs_dir else None
    harness = find_harness(configs_dir)
    if not cfg_path or not cfg_path.is_file() or not harness:
        return None
    with tempfile.TemporaryDirectory(prefix="benchmark_status_dryrun_") as tmp:
        try:
            proc = subprocess.run(
                ["python3", str(harness), str(cfg_path),
                 "--dry-run", "--no-resume", "--output-root", tmp],
                capture_output=True, text=True, timeout=120,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
    if proc.returncode != 0:
        return None
    return sum(1 for line in proc.stdout.splitlines() if line.startswith("[dry-run] "))


def discover_dst_configs(root: Path) -> list[str]:
    return sorted(p.name for p in list_config_dirs(root) if has_manifest(p))


# --- list mode ---------------------------------------------------------------

def iter_paths_to_copy(root: Path, configs: list[str] | None):
    """Paths (relative to root) a tidy sync should copy: manifest, BUILD_INFO,
    and per OK run its config json, log, and matching _id<hash> entries; a
    run whose hash can't be found is skipped (warning on stderr)."""
    root = Path(root)
    config_dirs = ([(n, root / n) for n in configs] if configs else
                    [(p.name, p) for p in list_config_dirs(root) if has_manifest(p)])
    for name, cdir in config_dirs:
        manifest = cdir / "benchmark_manifest.csv"
        if manifest.is_file():
            yield manifest.relative_to(root)
        build_info = cdir / "BUILD_INFO"
        if build_info.is_file():
            yield build_info.relative_to(root)
        by_mesh_set: dict[str, list[str]] = {}
        for run_id, row in read_manifest_last_rows(manifest).items():
            if row.get("status") == "OK":
                by_mesh_set.setdefault(row.get("mesh_set", ""), []).append(run_id)
        for mesh_set, run_ids in by_mesh_set.items():
            mesh_dir = cdir / mesh_set
            try:
                entries = list(mesh_dir.iterdir())
            except OSError:
                entries = []
            for run_id in run_ids:
                log_path = mesh_dir / "logs" / f"{run_id}.log"
                run_hash = hash_from_log(log_path) if log_path.is_file() else None
                if run_hash is None:
                    print(f"warning: no run hash for {name}/{mesh_set}/{run_id}, skipping",
                          file=sys.stderr)
                    continue
                marker = f"_id{run_hash}"
                config_json = mesh_dir / "_configs" / f"{run_id}.json"
                if config_json.is_file():
                    yield config_json.relative_to(root)
                if log_path.is_file():
                    yield log_path.relative_to(root)
                for e in entries:
                    if marker in e.name:
                        yield e.relative_to(root)
    logs_dir = root / "logs"
    if logs_dir.is_dir():
        yield from (p.relative_to(root) for p in logs_dir.iterdir())


# --- sync mode -----------------------------------------------------------

def parse_location(spec: str) -> tuple[str | None, str]:
    m = re.match(r"^([^/:]+):(.+)$", spec)
    return (m.group(1), m.group(2)) if m else (None, spec)


def rsync_src_arg(host, path: str) -> str:
    path = path.rstrip("/") + "/"
    return f"{host}:{path}" if host else path


def get_list(src: str, configs: list[str]) -> list[str]:
    """The list to copy: in-process for a local SRC, or one ssh call to a
    remote SRC feeding this script's own source into `python3 -`."""
    host, path = parse_location(src)
    if host:
        cmd = ["ssh", host, "python3", "-", "list", path, *configs]
        proc = subprocess.run(cmd, input=Path(__file__).read_text(),
                               capture_output=True, text=True)
        if proc.stderr:
            print(proc.stderr, end="", file=sys.stderr)
        if proc.returncode != 0:
            print(f"warning: remote list exited {proc.returncode}", file=sys.stderr)
        out = proc.stdout
    else:
        out = "\n".join(str(p) for p in iter_paths_to_copy(Path(path), configs))
    return [line for line in out.splitlines() if line.strip()]


def run_sync(src, dst, configs, configs_dir, dry_run) -> int:
    host, path = parse_location(src)
    paths = get_list(src, configs)
    dst_path = Path(dst)
    dst_path.mkdir(parents=True, exist_ok=True)
    fd, files_from = tempfile.mkstemp(prefix="benchmark_status_files_", suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            f.writelines(f"{p}\n" for p in paths)
        cmd = ["rsync", "-a", "-r"]
        if dry_run:
            cmd += ["-n", "-i"]
        cmd += [f"--files-from={files_from}", rsync_src_arg(host, path), f"{dst_path}/"]
        try:
            proc = subprocess.run(cmd)
        except OSError as e:
            print(f"rsync failed to start: {e}", file=sys.stderr)
            return 1
        if proc.returncode != 0:
            print(f"rsync exited {proc.returncode}", file=sys.stderr)
            return proc.returncode
    finally:
        os.unlink(files_from)
    if dry_run:
        return 0
    write_readme(dst_path, configs_dir)
    for name in sorted(configs or discover_dst_configs(dst_path)):
        rows = read_manifest_last_rows(dst_path / name / "benchmark_manifest.csv")
        finished = sum(1 for r in rows.values() if r.get("status") == "OK")
        planned = planned_count(configs_dir, name)
        print(f"{name}: {finished} finished in dst, {planned if planned is not None else '?'} planned")
    return 0


# --- README ------------------------------------------------------------------

LAYOUT_BLOCK = """\
<config>/                      one folder per benchmark config
  BUILD_INFO                   the binary behind every run in the folder
  benchmark_manifest.csv       one row per finished run: status, duration, log
  <mesh_set>/                  regular, refined, circular_refined, global_distortion
    swe_<...>_id<hash>/        one folder per mesh level of a run: diagnostics CSV, VTK snapshots, parameters.json
    swe_<...>_id<hash>_convergence.csv   errors per level and observed orders
    _configs/<run_id>.json     the parameter file the run was given
    logs/<run_id>.log          the solver output of the run
logs/<job>_<pbs id>/           PBS job logs: job.out and the harness output per config"""

RUN_FOLDER_TOKEN_ROWS = [
    "| `<eq>` | equation set, `nonlinear` or `linear` |",
    "| `<case>` | test case, e.g. `zonal_geostrophic_balance`, `unstable_jet`, `stationary_vortex` |",
    "| `_g`, `_h`, `_f`, `_u`, `_v` | gravity, mean depth, Coriolis parameter and background velocity, shown only when a run departs from the Earth defaults (g, 10 km, 2 Omega, 0, 0) |",
    "| `stab_<flux>_<beta>` | interface flux (`lhll` local HLL, `lrus` local Rusanov, `grus` global Rusanov, `cent` central) and stabilization parameter beta |",
    "| `zeta_elz` / `zeta_wcu[_g<gamma>]` | element-wise or weak-curl upwind vorticity (gamma shown when not 1) |",
    "| `_pen_norm` | normal penalty form (absent: Cartesian) |",
    "| `_cross` | cross penalization (nonlinear runs) |",
    "| `dg_p<k>` | polynomial order |",
    "| `<mesh>_<level>` | mesh family and level (`custom` in convergence CSV names) |",
    "| `dt`, `tf` | time step and final time in seconds |",
    "| `id<hash>` | hash of the full run settings, shared by all levels and the convergence CSV of one run |",
]


def render_provenance(dst: Path, configs: list[str]) -> list[str]:
    per_config = {n: i for n in configs if (i := parse_build_info(dst / n / "BUILD_INFO"))}
    if not per_config:
        return ["No BUILD_INFO found in any config."]
    values = list(per_config.values())
    if len(per_config) == len(configs) and all(v == values[0] for v in values):
        return [f"- `{k}`: {v}" for k, v in values[0].items()]
    lines = ["BUILD_INFO differs across configs (or is missing for some):", ""]
    for n in configs:
        info = per_config.get(n)
        lines.append(f"- **{n}**: no BUILD_INFO" if info is None else
                      f"- **{n}**: " + ", ".join(f"{k}={v}" for k, v in info.items()))
    return lines


def render_readme(dst: Path, configs_dir) -> str:
    configs = discover_dst_configs(dst)
    cfgs = {n: read_sweep_config(configs_dir, n) for n in configs}
    lines = [
        "# Benchmark output", "",
        "Benchmark output copied by benchmark_status.py; only finished runs "
        "are copied, so every run folder below is complete.",
        "", "## Provenance", "",
    ]
    lines += render_provenance(dst, configs)
    lines += ["", "## Status", "", f"Last sync: {datetime.now():%Y-%m-%d %H:%M}", "",
              "| config | mesh sets | orders | finished | diverged | planned |",
              "|---|---|---|---|---|---|"]
    all_diverged = []
    for name in configs:
        cfg = cfgs[name]
        rows = read_manifest_last_rows(dst / name / "benchmark_manifest.csv")
        finished = sum(1 for r in rows.values() if r.get("status") == "OK")
        diverged = diverged_runs(dst / name)
        all_diverged += [(name, rid, lv) for rid, _, lv, _ in diverged]
        planned = planned_count(configs_dir, name)
        planned_s = str(planned) if planned is not None else "?"
        if cfg is None:
            lines.append(f"| {name} | ? | ? | {finished} | {len(diverged)} | {planned_s} |")
            continue
        mesh_sets = ", ".join(cfg.get("mesh_sets", {}).keys())
        orders = [format_int_ranges(cfg.get("orders", []))]
        orders += [f"({ms} {format_int_ranges(s['orders'])})"
                   for ms, s in cfg.get("mesh_sets", {}).items()
                   if isinstance(s, dict) and "orders" in s]
        lines.append(f"| {name} | {mesh_sets} | {' '.join(orders)} | "
                      f"{finished} | {len(diverged)} | {planned_s} |")
    if all_diverged:
        lines += ["", "A diverged run stopped before its requested final time; "
                  "see the warning near the end of its log.", "", "Diverged runs:", ""]
        lines += [f"- {n} / {r}: {'level' if len(lv) == 1 else 'levels'} {', '.join(map(str, lv))}"
                  for n, r, lv in all_diverged]
    lines += ["", "## Configs", ""]
    lines += [f"- **{n}**: {cfgs[n].get('_comment', '') if cfgs[n] else '(no config found)'}"
              for n in configs]
    other = sorted(p.name for p in dst.iterdir()
                    if p.is_dir() and p.name not in configs and p.name != "logs")
    lines += ["", "## Layout", "", "```", LAYOUT_BLOCK]
    if other:
        lines.append(f"{', '.join(other)}/  other top-level folders in this copy")
    lines += ["```", "",
              "The run_id in `_configs/` and `logs/` reads "
              "`<mesh_set>_p<order>_stab<beta>_<penalty form>_<vorticity reconstruction>"
              "_cross<0|1>_g<gamma>_lvl<level>`, and the manifest lists it next to its status.",
              "", "## Run folder names", "",
              "Each output folder is named "
              "`swe_<eq>_<case>[_g|_h|_f|_u|_v<value>]_stab_<flux>_<beta>_zeta_<vorticity>"
              "[_pen_norm][_cross]_dg_p<k>_<mesh>_<level>_dt<s>_tf<s>_id<hash>`.",
              "", "| token | meaning |", "|---|---|"]
    lines += RUN_FOLDER_TOKEN_ROWS
    lines += ["", "Snapshot file names write the decimal point as `p` (`0p5`).", ""]
    return "\n".join(lines)


def write_readme(dst: Path, configs_dir) -> None:
    (dst / "README.md").write_text(render_readme(dst, configs_dir))


# --- report mode -----------------------------------------------------------

def get_pbs_jobs(user: str) -> list[dict] | None:
    try:
        proc = subprocess.run([QSTAT, "-f", "-F", "json"], capture_output=True, text=True, timeout=30)
    except OSError:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None
    return [
        {"id": jid, "name": j.get("Job_Name", "-"), "state": j.get("job_state", "-"),
         "exec_host": j.get("exec_host", "-"),
         "walltime": (j.get("resources_used") or {}).get("walltime", "-"),
         "queue": j.get("queue", "-")}
        for jid, j in (data.get("Jobs") or {}).items()
        if j.get("Job_Owner", "").startswith(user)
    ]


def render_pbs_section() -> str:
    jobs = get_pbs_jobs(getpass.getuser())
    if jobs is None:
        return "PBS: unavailable"
    lines = [f"PBS: {len(jobs)} job(s)"]
    lines += [f"  {j['id']} {j['name']} {j['state']} {j['exec_host']} {j['walltime']} {j['queue']}"
              for j in jobs]
    return "\n".join(lines)


def is_running(log_path, run_id, last_rows, manifest_path, now) -> bool:
    """Log touched in the last 30 minutes, with no manifest row appended
    since (the manifest file's own mtime is the only timestamp a CSV gives)."""
    try:
        log_mtime = log_path.stat().st_mtime
    except OSError:
        return False
    if now - log_mtime > RUNNING_WINDOW_S:
        return False
    if run_id in last_rows:
        try:
            manifest_mtime = manifest_path.stat().st_mtime
        except OSError:
            manifest_mtime = 0
        if manifest_mtime > log_mtime:
            return False
    return True


def log_progress(log_path) -> str:
    """Current level (of a convergence sweep) and simulated time, from the
    last level / final-time / snapshot-table lines seen."""
    total = cur = final = last_t = None
    try:
        with open(log_path, errors="replace") as f:
            for line in f:
                m = CONVERGENCE_LEVELS_RE.search(line)
                if m:
                    total = int(m.group(1))
                m = LEVEL_RE.search(line)
                if m:
                    cur, final, last_t = int(m.group(1)), None, None
                m = FINAL_TIME_RE.search(line)
                if m:
                    final = float(m.group(1))
                m = SNAP_ROW_RE.match(line)
                if m:
                    last_t = float(m.group(2))
    except OSError:
        return "progress unknown"
    parts = []
    if cur is not None and total is not None:
        parts.append(f"level {cur + 1}/{total}")
    if last_t is not None and final is not None:
        parts.append(f"t={last_t:.3g}/{final:.3g} s")
    return ", ".join(parts) if parts else "starting"


def tail_nonempty_lines(path, n) -> list[str]:
    try:
        with open(path, errors="replace") as f:
            lines = [line.rstrip("\n") for line in f]
    except OSError as e:
        return [f"(log unreadable: {e})"]
    return [line for line in lines if line.strip()][-n:]


def render_disk_section(root: Path) -> str:
    lines = [f"Disk ({root}):"]
    try:
        proc = subprocess.run(["df", "-h", str(root)], capture_output=True, text=True, timeout=15)
        lines.append(proc.stdout.rstrip("\n"))
    except OSError as e:
        lines.append(f"df failed: {e}")
    return "\n".join(lines)


def config_report(config_dir, name, configs_dir, now) -> dict:
    manifest_path = config_dir / "benchmark_manifest.csv"
    last_rows = read_manifest_last_rows(manifest_path)
    ok = sum(1 for r in last_rows.values() if r.get("status") == "OK")
    failed = [(rid, r.get("mesh_set", "")) for rid, r in last_rows.items() if r.get("status") != "OK"]
    running = []
    for log_path in sorted(config_dir.glob("*/logs/*.log")):
        run_id, mesh_set = log_path.stem, log_path.parent.parent.name
        if is_running(log_path, run_id, last_rows, manifest_path, now):
            running.append((mesh_set, run_id, log_path))
    return {"planned": planned_count(configs_dir, name), "ok": ok,
            "diverged": diverged_runs(config_dir), "failed": failed, "running": running}


def cmd_report(args) -> int:
    if not args.root:
        print("error: no root (pass ROOT or set VULPES_OUTPUT_ROOT)", file=sys.stderr)
        return 1
    root = Path(args.root)
    now = time.time()
    sections = [render_pbs_section()]

    names = sorted(p.name for p in list_config_dirs(root) if has_manifest(p) or has_build_info(p))
    config_lines, all_diverged, all_failed = [], [], []
    for name in names:
        try:
            rep = config_report(root / name, name, args.configs, now)
        except OSError as e:
            config_lines.append(f"{name}: error ({e})")
            continue
        planned_s = str(rep["planned"]) if rep["planned"] is not None else "?"
        config_lines.append(
            f"{name}: planned {planned_s}, OK {rep['ok']}, diverged {len(rep['diverged'])}, "
            f"failed {len(rep['failed'])}, running {len(rep['running'])}")
        config_lines += [f"  running {ms}/{rid}: {log_progress(lp)}" for ms, rid, lp in rep["running"]]
        all_diverged += [(name, *d) for d in rep["diverged"]]
        all_failed += [(name, ms, rid) for rid, ms in rep["failed"]]
    if config_lines:
        sections.append("\n".join(config_lines))

    if all_diverged:
        lines = ["Diverged runs:"]
        for name, run_id, mesh_set, levels, warning in all_diverged:
            label = "level" if len(levels) == 1 else "levels"
            lines += [f"  {name}/{run_id}: {label} {', '.join(map(str, levels))}", f"    {warning}"]
        sections.append("\n".join(lines))
    else:
        sections.append("Diverged runs: none")

    if all_failed:
        lines = ["Failed runs:"]
        for name, mesh_set, run_id in all_failed:
            log_path = root / name / mesh_set / "logs" / f"{run_id}.log"
            lines.append(f"  {name}/{run_id}")
            lines += [f"    {l}" for l in tail_nonempty_lines(log_path, 3)]
        sections.append("\n".join(lines))
    else:
        sections.append("Failed runs: none")

    sections.append(render_disk_section(root))
    print("\n\n".join(sections))
    return 0


# --- CLI -------------------------------------------------------------------

def cmd_list(args) -> int:
    for p in iter_paths_to_copy(Path(args.root), args.configs):
        print(p)
    return 0


def cmd_sync(args) -> int:
    return run_sync(args.src, args.dst, args.configs, args.configs_dir, args.dry_run)


SUBCOMMANDS = {"report", "sync", "list"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Status and sync for swe_main benchmark output.")
    sub = parser.add_subparsers(dest="command")

    p_report = sub.add_parser("report", help="Compact status report (the default).")
    p_report.add_argument("root", nargs="?", default=os.environ.get("VULPES_OUTPUT_ROOT"))
    p_report.add_argument("--configs", default=None, help="Sweep config json directory.")
    p_report.set_defaults(func=cmd_report)

    p_list = sub.add_parser("list", help="Print paths under ROOT a sync would copy.")
    p_list.add_argument("root")
    p_list.add_argument("configs", nargs="*")
    p_list.set_defaults(func=cmd_list)

    p_sync = sub.add_parser("sync", help="Copy finished runs from SRC to DST.")
    p_sync.add_argument("src")
    p_sync.add_argument("dst")
    p_sync.add_argument("configs", nargs="*")
    p_sync.add_argument("--configs", dest="configs_dir", default=None,
                         help="Sweep config json directory.")
    p_sync.add_argument("--dry-run", action="store_true")
    p_sync.set_defaults(func=cmd_sync)

    return parser


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] not in SUBCOMMANDS:
        argv = ["report", *argv]
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
