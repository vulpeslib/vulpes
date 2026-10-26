#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2026 by the vulpes authors.
##
## This file is part of vulpes.
##
## vulpes is free software; you can redistribute it and/or modify
## it under the terms of the GNU General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## vulpes is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
## General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

## Author: Franco Dassi <franco.dassi@unimib.it>
## Author: Matteo Caldana <matteo.caldana@polimi.it>
## Author: Pedro Peixoto <ppeixoto@usp.br>

# Define a map of file extensions to comment characters
declare -A comment_chars=(
    ["sh"]="##"   # Shell script
    ["py"]="##"   # Python script
    ["cpp"]="//"  # C++ source file
    ["hpp"]="//"  # C++ header file
    ["yml"]="##"  # yaml
    ["txt"]="##"  # CMakeLists
    ["cmake"]="#" # CMake module
)

filenamein="$1"

# Get the file extension of the target file
extension="${filenamein##*.}"

# Check if the file extension has a corresponding comment character
if [ -z "${comment_chars[$extension]}" ]; then
    echo "No comment character defined for file extension .$extension"
    exit 1
fi

comment_char="${comment_chars[$extension]}"
first_line=$(head -n 1 "$filenamein")
copyright_file="$(dirname "$0")/COPYRIGHT"

if [ "${first_line:0:2}" = "#!" ]; then
    {
        head -n 1 $filenamein
        sed -e "s|^|$comment_char |" -e "s| *$||" "$copyright_file"
        echo
        tail -n+2 $filenamein
    } >$filenamein.tmp
    cat "$filenamein.tmp" >"$filenamein" && rm "$filenamein.tmp"
else
    {
        sed -e "s|^|$comment_char |" -e "s| *$||" "$copyright_file"
        echo
        cat $filenamein
    } >$filenamein.tmp
    cat "$filenamein.tmp" >"$filenamein" && rm "$filenamein.tmp"
fi
