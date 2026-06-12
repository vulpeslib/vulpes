#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2025 by the vulpes authors.
##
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
## along with Vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

## Author: Matteo Caldana <matteo.caldana@polimi.it>
## Author: Pedro Peixoto <ppeixoto@usp.br>

# usage: ./run_cppcheck.sh <vulpes home dir> <vulpes build dir>
# NOTE: you need to build the project with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`

basedir="$1"
build_dir="$2"
if [ -z "$basedir" ] || [ -z "$build_dir" ]; then
    cat <<'USAGE' >&2
Usage: ./run_cppcheck.sh <vulpes home dir> <vulpes build dir>
Note: you need to build the project with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
USAGE
    exit 1
fi

# since we mirror the scipy implementation, we do not handle static analysis
exclude_file="ckdtree_decl.hpp"

# Find all .hpp files, excluding thirdparty directory
hpp_files=$(find "$basedir/vulpes" -type f -name "*.hpp" | grep -v "$exclude_file")

if [ -z "$hpp_files" ]; then
    echo "No .hpp files found in $basedir"
    exit 1
fi

# Common cppcheck options
cppcheck_opts="--enable=all --cppcheck-build-dir=$build_dir --std=c++20 \
--check-level=exhaustive \
--suppress=missingIncludeSystem \
--suppress=useStlAlgorithm \
--suppress=unusedFunction \
--suppress=unusedStructMember \
--suppress=duplInheritedMember \
--suppress=postfixOperator \
--suppress=unmatchedSuppression"

# Run with compile commands first (skipped if compile_commands.json is absent)
echo "Running cppcheck with compile commands..."
if [ ! -f "$build_dir/compile_commands.json" ]; then
    echo "WARNING: $build_dir/compile_commands.json not found; skipping project check."
    echo "         Build with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON to enable it."
    status_project_run=0
else
    cppcheck --project=$build_dir/compile_commands.json $cppcheck_opts \
        -i$basedir/thirdparty
    status_project_run=$?
fi

# Run dry run
echo "Running dry run check..."
cppcheck $cppcheck_opts --suppress=missingInclude $basedir/vulpes
status_dry_run=$?

# Run direct check on all .hpp files
echo "Running direct check on .hpp files..."
cppcheck $cppcheck_opts --suppress=missingInclude $hpp_files
status_hpp_run=$?

if [ $status_project_run -eq 0 ] && [ $status_dry_run -eq 0 ] && [ $status_hpp_run -eq 0 ]; then
    echo "cppcheck analysis PASSED"
    exit 0
else
    echo "cppcheck analysis FAILED"
    exit 1
fi
