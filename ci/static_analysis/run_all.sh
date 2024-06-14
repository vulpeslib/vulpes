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
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
## General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with Vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

## Author: Matteo Caldana <matteo.caldana@polimi.it>

# usage: ./run_all.sh [<vulpes home dir>] [<vulpes build dir>]

if [ -z "$1" ]; then
    basedir="/workspaces/vulpes"
else
    basedir="$1"
fi

if [ -z "$1" ]; then
    builddir="$basedir"/build
else
    builddir="$1"
fi

# TODO: check builddir exists and has cmake -DCMAKE_EXPORT_COMPILE_COMMANDS=ON .

$basedir/ci/static_analysis/run_cppcheck.sh $basedir $builddir
$basedir/ci/static_analysis/run_clang_tidy.sh $basedir $builddir
$basedir/ci/static_analysis/run_cpplint.sh $basedir $builddir