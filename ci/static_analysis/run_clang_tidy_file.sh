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

# usage: ./run_clang_tidy_file.sh <filename> <vulpes home dir> <vulpes build dir>

# parse input variables
filenamein="$1"
basedir="$2"
builddir="$3"

echo "Running clang tidy for $filenamein"
clang-tidy-18 --config-file=$basedir/.clang-tidy \
    -p $builddir --use-color $filenamein -extra-arg=-std=c++20
