#!/usr/bin/env python3
## ----------------------------------------------------------------------
##
## Copyright (C) 2024 - 2026 by the Vulpes authors.
## This file is part of Vulpes.
##
## Vulpes is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## Vulpes is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
## General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
##
## ----------------------------------------------------------------------

"""Shallow-water benchmark sweep: mesh set x polynomial order x stabilization parameter.

All settings live in a config JSON (default: benchmark.json next to this
script) so a user only edits that file. See benchmark.json for the schema
and path-resolution conventions: base_json and run_cwd resolve relative to
the CONFIG file's own directory (not this script's), so a config can live
anywhere, e.g. under a separate sweep workspace.

Output goes to <output root>/<config name>/, where the output root is given
by --output-root or the VULPES_OUTPUT_ROOT environment variable (the run
refuses to start without one). It is chosen per machine, never by the
config, so heavy output never lands in the source tree. A config
key "parameter_overrides" (section -> key -> value) is applied to the base
parameter file before any per-run sweep values; omit it to leave the base
file as is.

Usage:
    python3 benchmark_swe.py [config.json] [--dry-run] [--resume | --no-resume] [--orders N ...] [--shard I/N]

A config need not live next to this script; run it from wherever the config
sits, e.g. from a sibling sweep-configs directory:

    python3 /path/to/benchmark_swe.py configs/steady.json --dry-run

A full sweep (many combos, each a multi-level convergence run) can take
hours. Run it detached from the terminal with nohup so it survives a
disconnected SSH/tmux session, and keep the top-level progress log (each
run's own output already goes to its own log file under the output root, this
just captures the sweep's own start/done/summary lines):

    nohup python3 benchmark_swe.py benchmark.json > benchmark_swe.out 2>&1 &

Then check progress with:
    tail -f benchmark_swe.out
    tail -f <output root>/<config name>/<mesh_set>/logs/<run_id>.log   # a single run's log
    cat <output root>/<config name>/benchmark_manifest.csv             # completed/failed runs

If the sweep is interrupted (session killed, machine reboot, etc.), rerun
the same command: completed combos are skipped by default (resume=true in
the config, or force it with --resume / --no-resume on the command line).

Uses only the standard library so nothing needs to be added to the
devcontainer or the Apptainer image.
"""

from __future__ import annotations

import argparse
import copy
import csv
import fcntl
import itertools
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def physical_core_count() -> int:
    """Physical (non-SMT) core count from /proc/cpuinfo; falls back to
    os.cpu_count() (logical count, i.e. no SMT adjustment -- matches this
    function's absence) if unavailable or unparseable, e.g. non-Linux hosts
    or VMs missing 'physical id'/'core id' fields. This cluster's FP-heavy
    assembly code sees little benefit from SMT siblings, so physical cores
    are the more meaningful ceiling when we can determine them, but an
    under-confident guess (e.g. blindly halving) would be worse than no
    adjustment on machines where the fields don't mean what we assume."""
    logical = os.cpu_count() or 1
    try:
        physid_cores: dict[str, set[str]] = {}
        cur_phys = None
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("physical id"):
                    cur_phys = line.split(":")[1].strip()
                elif line.startswith("core id") and cur_phys is not None:
                    physid_cores.setdefault(cur_phys, set()).add(line.split(":")[1].strip())
        physical = sum(len(v) for v in physid_cores.values())
        if physical:
            return physical
    except Exception:
        pass
    return logical


def set_by_path(d: dict, section: str, key: str, value) -> None:
    d[section][key] = value


def apply_parameter_overrides(base_template: dict, overrides: dict) -> None:
    """Apply config["parameter_overrides"] (section -> key -> value) to the
    base template in place, creating sections as needed. Runs once before
    any per-run sweep values are set."""
    for section, keys in overrides.items():
        base_template.setdefault(section, {})
        for key, value in keys.items():
            set_by_path(base_template, section, key, value)


class Run:
    def __init__(
        self,
        mesh_set: str,
        order: int,
        stab: float,
        penalty_form: str,
        vorticity_reconstruction: str,
        cross_penalization: bool,
        vorticity_upwind_strength: float,
        mesh_level: int,
    ):
        self.mesh_set = mesh_set
        self.order = order
        self.stab = stab
        self.penalty_form = penalty_form
        self.vorticity_reconstruction = vorticity_reconstruction
        self.cross_penalization = cross_penalization
        self.vorticity_upwind_strength = vorticity_upwind_strength
        self.mesh_level = mesh_level
        self.run_id = (
            f"{mesh_set}_p{order}_stab{stab}_{penalty_form}_{vorticity_reconstruction}"
            f"_cross{int(cross_penalization)}_g{vorticity_upwind_strength}_lvl{mesh_level}"
        )

    def __repr__(self):
        return self.run_id


def build_run_json(
    base_template: dict,
    mesh_sets: dict,
    output_root: str,
    run: Run,
    do_convergence: bool,
) -> dict:
    cfg = copy.deepcopy(base_template)
    set_by_path(cfg, "Mesh information", "mesh_kind", "custom")
    set_by_path(cfg, "Mesh information", "mesh_path", mesh_sets[run.mesh_set])
    set_by_path(
        cfg, "Mesh information", "output_path", f"{output_root}/{run.mesh_set}"
    )
    set_by_path(cfg, "Mesh information", "do_convergence", do_convergence)
    set_by_path(cfg, "Mesh information", "convergence_levels", run.mesh_level)
    set_by_path(cfg, "Space-time discretization", "order", run.order)
    set_by_path(cfg, "Problem parameters", "stabilization_parameter", run.stab)
    set_by_path(cfg, "Problem parameters", "penalty_form", run.penalty_form)
    set_by_path(
        cfg,
        "Problem parameters",
        "vorticity_reconstruction",
        run.vorticity_reconstruction,
    )
    set_by_path(
        cfg, "Problem parameters", "cross_penalization", run.cross_penalization
    )
    set_by_path(
        cfg,
        "Problem parameters",
        "vorticity_upwind_strength",
        run.vorticity_upwind_strength,
    )
    return cfg


def build_command(
    execution: dict, run_cwd: Path, json_path: Path, output_root: Path
) -> list[str]:
    mode = execution["mode"]
    if mode == "local":
        return [execution["executable"], str(json_path)]
    if mode == "apptainer":
        ap = execution["apptainer"]
        repo_root = str(run_cwd.parent)
        return [
            ap["apptainer_bin"],
            "exec",
            "--bind",
            f"{repo_root}:{repo_root}",
            "--bind",
            f"{output_root}:{output_root}",
            ap["sif_path"],
            *shlex.split(ap["mpirun_bin"]),
            "-n",
            str(ap["n_procs"]),
            ap["executable"],
            str(json_path),
        ]
    raise ValueError(f"Unknown execution mode: {mode}")


# swe_main exit codes: 0 = OK, EXIT_DIVERGED = diverged (still a finished
# run, just stopped early), anything else = FAIL. Mirrors kExitDiverged in
# swe_main.cpp.
EXIT_DIVERGED = 3


def load_manifest_statuses(manifest_path: Path) -> dict[str, set[str]]:
    """run_id -> set of statuses seen across all its manifest rows."""
    statuses: dict[str, set[str]] = {}
    if not manifest_path.exists():
        return statuses
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            statuses.setdefault(row["run_id"], set()).add(row.get("status", "FAIL"))
    return statuses


def load_completed_runs(manifest_path: Path) -> set[str]:
    """Run ids finished (OK or DIVERGED): resume treats a diverged run the
    same as OK, since rerunning it would just reproduce the same blow-up."""
    statuses = load_manifest_statuses(manifest_path)
    return {run_id for run_id, s in statuses.items() if s & {"OK", "DIVERGED"}}


MANIFEST_FIELDS = [
    "run_id",
    "mesh_set",
    "mesh_level",
    "order",
    "stabilization_parameter",
    "penalty_form",
    "vorticity_reconstruction",
    "cross_penalization",
    "vorticity_upwind_strength",
    "status",
    "returncode",
    "duration_s",
    "log_path",
]
_manifest_lock = threading.Lock()


def append_manifest(manifest_path: Path, row: dict) -> None:
    # The file lock serializes drivers of other shards appending to the same manifest.
    with _manifest_lock, open(manifest_path, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if os.fstat(f.fileno()).st_size == 0:
            writer.writeheader()
        writer.writerow(row)
        f.flush()

def execute_run(
    run: Run,
    cmd: list[str],
    run_cwd: Path,
    log_path: Path,
    threads_per_run: int,
    manifest_path: Path,
    dry_run: bool,
) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

    if dry_run:
        print(f"[dry-run] {run.run_id}: cd {run_cwd} && " + " ".join(cmd))
        return

    env = os.environ.copy()
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[var] = str(threads_per_run)

    print(f"[start] {run.run_id}")
    start = time.time()
    with open(log_path, "w") as log_file:
        log_file.write("$ " + " ".join(cmd) + "\n\n")
        log_file.flush()
        proc = subprocess.run(
            cmd, cwd=run_cwd, env=env, stdout=log_file, stderr=subprocess.STDOUT
        )
    duration = time.time() - start
    if proc.returncode == 0:
        status = "OK"
    elif proc.returncode == EXIT_DIVERGED:
        status = "DIVERGED"
    else:
        status = "FAIL"
    print(f"[{status}] {run.run_id} ({duration:.1f}s) -> {log_path}")

    append_manifest(
        manifest_path,
        {
            "run_id": run.run_id,
            "mesh_set": run.mesh_set,
            "mesh_level": run.mesh_level,
            "order": run.order,
            "stabilization_parameter": run.stab,
            "penalty_form": run.penalty_form,
            "vorticity_reconstruction": run.vorticity_reconstruction,
            "cross_penalization": run.cross_penalization,
            "vorticity_upwind_strength": run.vorticity_upwind_strength,
            "status": status,
            "returncode": proc.returncode,
            "duration_s": f"{duration:.1f}",
            "log_path": str(log_path),
        },
    )


def main() -> int:
    # argparse.BooleanOptionalAction (--resume/--no-resume below) needs 3.9+;
    # fail with a clear message instead of a cryptic AttributeError on older
    # cluster-default Pythons.
    if sys.version_info < (3, 9):
        print(
            f"benchmark_swe.py requires Python 3.9+, found "
            f"{sys.version.split()[0]}.",
            file=sys.stderr,
        )
        return 1

    # Line-buffer stdout even when redirected to a file (nohup ... > out.log),
    # so `tail -f` shows progress as it happens instead of only on exit.
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[attr-defined]

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "config",
        nargs="?",
        default=None,
        help="Path to the benchmark config JSON (default: benchmark.json next to this "
        "script; an explicit path is resolved relative to the current directory).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands that would run without executing them.",
    )
    parser.add_argument(
        "--resume",
        dest="resume",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Skip combos already OK in the manifest (--no-resume forces a full "
        "rerun). Overrides the config file's 'resume' setting.",
    )
    parser.add_argument(
        "--orders",
        type=int,
        nargs="+",
        default=None,
        help="Run only these polynomial orders out of the config's, e.g. "
        "'--orders 1 2 3' for a fast first pass; a later run without the flag "
        "resumes with the rest.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help="Number of runs in parallel. Overrides the config's execution.jobs.",
    )
    parser.add_argument(
        "--output-root",
        default=os.environ.get("VULPES_OUTPUT_ROOT"),
        help="Directory receiving <config name>/ with all output (default: the "
        "VULPES_OUTPUT_ROOT environment variable).",
    )
    parser.add_argument(
        "--shard",
        metavar="I/N",
        default=None,
        help="Run only every N-th combo, starting at index I (0 <= I < N), of "
        "those the config and --orders select, so N drivers (e.g. one per node) "
        "share one config without overlap.",
    )
    args = parser.parse_args()
    if not args.output_root:
        parser.error(
            "no output root: pass --output-root or set VULPES_OUTPUT_ROOT "
            "(for example by sourcing benchmarks/env.sh)"
        )
    shard = None
    if args.shard is not None:
        try:
            shard_index, shard_count = (int(x) for x in args.shard.split("/"))
        except ValueError:
            parser.error("--shard expects I/N, e.g. 0/3")
        if not 0 <= shard_index < shard_count:
            parser.error("--shard needs 0 <= I < N")
        shard = (shard_index, shard_count)

    script_dir = Path(__file__).resolve().parent
    # No config given: default to benchmark.json next to the script. An
    # explicit path resolves relative to the current directory (Path.resolve()
    # default), so a config can be run from wherever it lives.
    config_path = (script_dir / "benchmark.json") if args.config is None else Path(args.config)
    config_path = config_path.resolve()
    config = load_json(config_path)
    # base_json and run_cwd are resolved relative to the config file's own
    # directory, not this script's, so a config can live anywhere (e.g. a
    # separate sweep workspace); the output root is chosen per machine.
    config_root = config_path.parent

    base_json_path = config_root / config["base_json"]
    base_template = load_json(base_json_path)
    apply_parameter_overrides(base_template, config.get("parameter_overrides", {}))

    run_cwd = (config_root / config["run_cwd"]).resolve()
    output_root_abs = (Path(args.output_root) / config_path.stem).resolve()
    output_root_abs.mkdir(parents=True, exist_ok=True)

    execution = config["execution"]
    jobs = args.jobs if args.jobs is not None else int(execution["jobs"])
    threads_per_run = int(execution["threads_per_run"])
    procs_per_job = (
        int(execution["apptainer"]["n_procs"]) if execution["mode"] == "apptainer" else 1
    )
    requested_cores = jobs * procs_per_job * threads_per_run
    phys_cores = physical_core_count()
    if requested_cores > phys_cores:
        procs_note = f" * n_procs({procs_per_job})" if execution["mode"] == "apptainer" else ""
        print(
            f"WARNING: jobs({jobs}){procs_note} * threads_per_run({threads_per_run}) = "
            f"{requested_cores} exceeds physical cores ({phys_cores}, "
            f"{os.cpu_count()} logical with SMT). Runs may oversubscribe the machine."
        )

    resume = args.resume if args.resume is not None else bool(config.get("resume", True))
    manifest_path = output_root_abs / "benchmark_manifest.csv"
    completed = load_completed_runs(manifest_path) if resume else set()

    penalty_forms = config.get(
        "penalty_forms",
        [base_template.get("Problem parameters", {}).get("penalty_form", "cartesian")],
    )
    vorticity_reconstructions = config.get(
        "vorticity_reconstructions",
        [base_template.get("Problem parameters", {}).get("vorticity_reconstruction", "elementwise")],
    )
    cross_penalizations = config.get(
        "cross_penalizations",
        [base_template.get("Problem parameters", {}).get("cross_penalization", True)],
    )
    vorticity_upwind_strengths = config.get(
        "vorticity_upwind_strengths",
        [base_template.get("Problem parameters", {}).get("vorticity_upwind_strength", 1.0)],
    )
    # Mesh refinement level(s) to run, config-level default (per-mesh_set
    # override below). Written into Mesh information/convergence_levels per
    # run; default keeps base_json's own value (old configs without this key
    # are unaffected).
    default_mesh_levels = config.get(
        "mesh_levels",
        [base_template.get("Mesh information", {}).get("convergence_levels")],
    )
    # Whether each run does a full 0..level convergence sequence or a single
    # case at that level, config-level default (per-mesh_set override
    # below); not swept, written into Mesh information/do_convergence.
    # Default keeps base_json's own value.
    default_do_convergence = config.get(
        "do_convergence",
        base_template.get("Mesh information", {}).get("do_convergence"),
    )
    # Specific (penalty_form, vorticity_reconstruction) pairs to drop from the
    # cross-product, e.g. combinations already known to be unusable (e.g.
    # normal+elementwise diverges).
    excluded_pv_pairs = {
        (pair["penalty_form"], pair["vorticity_reconstruction"])
        for pair in config.get("exclude_combos", [])
    }
    # gamma only matters for vorticity_reconstruction="weak_curl_upwind";
    # drop redundant (elementwise, gamma) combos, keeping just the first
    # (canonical) gamma value there.
    canonical_gamma = vorticity_upwind_strengths[0]

    # mesh_sets entries are either a path string, or an object overriding
    # path/mesh_levels/do_convergence/stabilization_parameters/orders for
    # that one set; keys absent from the object fall back to the
    # config-level value above.
    mesh_paths: dict[str, str] = {}
    do_convergence_by_set: dict[str, bool] = {}
    runs: list[Run] = []
    for mesh_set, spec in config["mesh_sets"].items():
        overrides = spec if isinstance(spec, dict) else {}
        mesh_paths[mesh_set] = overrides["path"] if overrides else spec
        do_convergence_by_set[mesh_set] = overrides.get(
            "do_convergence", default_do_convergence
        )
        set_orders = overrides.get("orders", config["orders"])
        if args.orders is not None:
            set_orders = [p for p in set_orders if p in args.orders]
        for order, stab, penalty_form, vorticity_reconstruction, \
            cross_penalization, vorticity_upwind_strength, mesh_level in itertools.product(
            set_orders,
            overrides.get("stabilization_parameters", config["stabilization_parameters"]),
            penalty_forms,
            vorticity_reconstructions,
            cross_penalizations,
            vorticity_upwind_strengths,
            overrides.get("mesh_levels", default_mesh_levels),
        ):
            if (penalty_form, vorticity_reconstruction) in excluded_pv_pairs:
                continue
            if (vorticity_reconstruction == "elementwise"
                    and vorticity_upwind_strength != canonical_gamma):
                continue
            runs.append(Run(
                mesh_set,
                order,
                stab,
                penalty_form,
                vorticity_reconstruction,
                cross_penalization,
                vorticity_upwind_strength,
                mesh_level,
            ))

    # Sharding precedes the resume filter, so shards stay disjoint across restarts.
    if shard is not None:
        runs = runs[shard[0]::shard[1]]
    skipped = [r for r in runs if r.run_id in completed]
    pending = [r for r in runs if r.run_id not in completed]
    shard_note = f" (shard {shard[0]}/{shard[1]})" if shard is not None else ""
    print(
        f"Total combos{shard_note}: {len(runs)} | already OK (skipped): {len(skipped)} | "
        f"to run: {len(pending)}"
    )

    tasks = []
    for run in pending:
        run_json = build_run_json(
            base_template, mesh_paths, str(output_root_abs), run,
            do_convergence_by_set[run.mesh_set],
        )
        config_dir = output_root_abs / run.mesh_set / "_configs"
        config_dir.mkdir(parents=True, exist_ok=True)
        run_json_path = config_dir / f"{run.run_id}.json"
        with open(run_json_path, "w") as f:
            json.dump(run_json, f, indent=2)

        log_path = output_root_abs / run.mesh_set / "logs" / f"{run.run_id}.log"
        cmd = build_command(execution, run_cwd, run_json_path, output_root_abs)
        tasks.append((run, cmd, log_path))

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [
            pool.submit(
                execute_run,
                run,
                cmd,
                run_cwd,
                log_path,
                threads_per_run,
                manifest_path,
                args.dry_run,
            )
            for run, cmd, log_path in tasks
        ]
        for f in futures:
            f.result()

    if args.dry_run:
        return 0

    final_statuses = load_manifest_statuses(manifest_path)
    n_ok = sum("OK" in final_statuses.get(r.run_id, ()) for r in runs)
    n_diverged = sum(
        "OK" not in final_statuses.get(r.run_id, ())
        and "DIVERGED" in final_statuses.get(r.run_id, ())
        for r in runs
    )
    n_fail = len(runs) - n_ok - n_diverged
    print(
        f"\nDone: {n_ok}/{len(runs)} OK, {n_diverged} diverged, {n_fail} failed. "
        f"Manifest: {manifest_path}"
    )
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
