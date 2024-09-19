#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2024 by the Vulpes authors.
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

# usage: ./run_all_static_checks.sh [<vulpes home dir>] [<vulpes build dir>]

if [ -z "$1" ]; then
    basedir="/workspaces/vulpes"
else
    basedir="$1"
fi

if [ -z "$2" ]; then
    builddir="$basedir"/build
else
    builddir="$2"
fi

if [ ! -d "$builddir" ]; then
    echo "ERROR: Build directory $builddir does not exist"
    exit 1
fi

if [ ! -e "$builddir/compile_commands.json" ]; then
    echo "ERROR: Cannot find compile commands. Make sure to run cmake with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON"
    exit 1
fi

echo "Running: cppcheck"
$basedir/ci/static_analysis/run_cppcheck.sh $basedir $builddir
cppcheck_status=$?
echo "Final status: ${cppcheck_status}"
echo "##############################################################"

echo "Running: cpplint"
$basedir/ci/static_analysis/run_cpplint.sh $basedir $builddir
cpplint_status=$?
echo "Final status: ${cpplint_status}"
echo "##############################################################"

echo "Running: clang-tidy"
$basedir/ci/static_analysis/run_clang_tidy.sh $basedir $builddir
clangtidy_status=$?
echo "Final status: ${clangtidy_status}"
echo "##############################################################"

if [ $cppcheck_status -eq 0 ] && [ $clangtidy_status -eq 0 ] && [ $cpplint_status -eq 0 ]; then
    echo "All static checks were successful."
    exit 0
else
    echo "Failed static checks."
    exit 1
fi
