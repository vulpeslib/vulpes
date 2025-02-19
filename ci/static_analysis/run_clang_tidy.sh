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

# List of files to exclude
excluded_files=("file1.cpp" "file2.hpp")  # Add filenames to exclude

cpp_files=($(find "$basedir/vulpes" "$basedir/test" "$basedir/examples" -type f \( -name "*.hpp" -o -name "*.cpp" \)))

all_successful=true
total_files=${#cpp_files[@]}
processed=0

for file in "${cpp_files[@]}"; do
    filename=$(basename "$file")

    # Skip files containing list of quadrature points
    if [[ "$filename" == *".tri."* || "$filename" == *".tet."* ]]; then
        echo "Skipping $filename"
        ((processed++))
        continue
    fi

    echo "Checking $filename ($((processed + 1))/$total_files)"
    
    "$basedir/ci/static_analysis/run_clang_tidy_file.sh" "$file" "$basedir" "$builddir"
    if [ $? -ne 0 ]; then
        all_successful=false
    fi

    ((processed++))
done

if $all_successful; then
    echo "All files passed."
    exit 0
else
    echo "Some files failed static analysis."
    exit 1
fi
