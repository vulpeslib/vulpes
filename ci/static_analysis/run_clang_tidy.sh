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

# usage: ./run_clang_tidy.sh <vulpes home dir> <vulpes build dir>

basedir="$1"
builddir="$2"

cpp_files=($(find $basedir/vulpes $basedir/test -type f -name "*.hpp" -o -name "*.cpp"))

all_successful=true
for file in "${cpp_files[@]}"; do
    ${basedir}/ci/static_analysis/run_clang_tidy_file.sh $file $basedir $builddir
    if [ $? -ne 0 ]; then
        all_successful=false
    fi
done

if $all_successful; then
    exit 0
else
    exit 1
fi
