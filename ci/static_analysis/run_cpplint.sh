#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2025 by the Vulpes authors.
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
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
## General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with Vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

## Author: Matteo Caldana <matteo.caldana@polimi.it>

# usage: ./run_cpplint.sh <vulpes home dir> <vulpes build dir>

basedir="$1"
builddir="$2"
if [ -z "$basedir" ] || [ -z "$builddir" ]; then
    cat <<'USAGE' >&2
Usage: ./run_cpplint.sh <vulpes home dir> <vulpes build dir>
Note: you need to build the project with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON
USAGE
    exit 1
fi

python3 $basedir/thirdparty/cpplint/cpplint.py \
    --verbose=0 \
    --filter=-whitespace/indent_namespace,-readability/todo,-runtime/references,-readability/braces,-build/include_order,-readability/nolint,-runtime/arrays,-build/c++17,-whitespace/newline \
    --repository=$basedir --recursive --exclude=$basedir/thirdparty --exclude=$basedir/examples \
    --exclude=$builddir $basedir
