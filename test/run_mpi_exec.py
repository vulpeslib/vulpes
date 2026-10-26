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


import os
import sys
import argparse
import subprocess
import time


def is_executable(path):
    """Check if path is an executable file."""
    if os.path.isfile(path):
        if os.name == 'posix':
            return os.access(path, os.X_OK)
        elif os.name == 'nt':
            return path.lower().endswith('.exe')
    return False


def discover_tests(folder):
    """Discover executables in the given folder."""
    tests = []
    for entry in sorted(os.listdir(folder)):
        full_path = os.path.join(folder, entry)
        if is_executable(full_path):
            tests.append(full_path)
    return tests


def run_tests(tests, procs, mpi_cmd, verbose=False):
    """Run each MPI test with specified number of processes and collect results."""
    results = []
    # Determine padding width based on longest test name
    widths = [len(os.path.basename(t)) for t in tests]
    name_width = max(widths) if widths else 0

    for idx, test in enumerate(tests, start=1):
        test_name = os.path.basename(test)
        padded_name = test_name.ljust(name_width)
        cmd = [mpi_cmd, '-n', str(procs), '--allow-run-as-root', test]
        print(f"Test #{idx}: {padded_name} (procs={procs}) ... ", end='', flush=True)
        start_time = time.time()
        try:
            proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            duration = time.time() - start_time
            passed = (proc.returncode == 0)
        except Exception as e:
            duration = time.time() - start_time
            passed = False
            proc = None
            print(f"ERROR running test: {e}")

        status = "Passed" if passed else "Failed"
        print(f"{status} ({duration:.2f}s)")

        # Verbose output
        if verbose and proc:
            if proc.stdout:
                print(f"--- stdout of {test_name} ---")
                print(proc.stdout)
            if proc.stderr:
                print(f"--- stderr of {test_name} ---")
                print(proc.stderr)

        stdout = proc.stdout if proc else ''
        stderr = proc.stderr if proc else ''
        results.append((test_name, passed, duration, stdout, stderr))
    return results


def summarize(results):
    """Print a summary of test results."""
    total = len(results)
    passed = sum(1 for _, ok, _, _, _ in results if ok)
    failed = total - passed
    print("\n-------------------------\n")
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    if failed > 0:
        print("\nFailed tests:")
        for name, ok, _, _, _ in results:
            if not ok:
                print(f" - {name}")
    print("\n-------------------------\n")
    sys.exit(failed)


def main():
    parser = argparse.ArgumentParser(description="A simple MPI-based test runner (ctest-like)")
    parser.add_argument("folder", help="Folder containing MPI executables to run as tests.")
    parser.add_argument('-n', '--procs', type=int, default=1,
                        help='Number of MPI processes to use for each test.')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Print stdout/stderr for each test.')
    parser.add_argument('--mpi-cmd', default='mpirun',
                        help='MPI launch command (e.g., mpirun or mpiexec).')
    args = parser.parse_args()

    if not os.path.isdir(args.folder):
        print(f"Error: '{args.folder}' is not a directory.")
        sys.exit(1)

    tests = discover_tests(args.folder)
    tests = [t for t in tests if t.find("mpi_test_dae_imex") == -1]
    if not tests:
        print(f"No executable tests found in '{args.folder}'.")
        sys.exit(1)

    results = run_tests(tests, args.procs, args.mpi_cmd, args.verbose)
    summarize(results)

if __name__ == "__main__":
    main()
