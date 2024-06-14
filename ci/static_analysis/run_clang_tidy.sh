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

basedir="/workspaces/vulpes"

# Define the array of file extensions and directories to search for
extensions=("cpp" "hpp")
directories=("vulpes" "test")

# Initialize the find command with the search directories
find_cmd="find"
for dir in "${directories[@]}"; do
    find_cmd+=" $basedir/$dir"
done
find_cmd+=" -type f \\( "

# Loop through the extensions array to build the name conditions
for ext in "${extensions[@]}"; do
    find_cmd+=" -o -name '*.$ext'"
done

# Remove the initial '-o' from the command
find_cmd=${find_cmd/-o /}

# Add the -exec part to run the script for each file found
find_cmd="${find_cmd} \\) -exec ${basedir}/ci/static_analysis/run_clang_tidy.sh {} \;"