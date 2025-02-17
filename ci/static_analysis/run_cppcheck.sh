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

# usage: ./run_cppcheck.sh <vulpes home dir> <vulpes build dir>
# NOTE: you need to build the project with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`

basedir="$1"
build_dir="$2"

cppcheck --project=$build_dir/compile_commands.json --enable=all \
    --cppcheck-build-dir=$build_dir --std=c++20 --check-level=exhaustive \
    --suppress=missingIncludeSystem \
    --suppress=useStlAlgorithm \
    --suppress=unusedFunction \
    -i$basedir/test -i$basedir/thirdparty
status_project_run=$?

cppcheck --enable=all --cppcheck-build-dir=$build_dir --std=c++20 \
    --check-level=exhaustive \
    --suppress=missingIncludeSystem \
    --suppress=useStlAlgorithm \
    --suppress=unusedFunction \
    --suppress=missingInclude \
    $basedir/vulpes
status_dry_run=$?

if [ $status_project_run -eq 0 ] && [ $status_dry_run -eq 0 ]; then
    echo "cppcheck analysis PASSED"
    exit 0
else
    echo "cppcheck analysis FAILED"
    exit 1
fi
