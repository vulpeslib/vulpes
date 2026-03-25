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

## Author: Francesco Daniele <francesco.daniele@polimi.it>
## Author: Franco Dassi <franco.dassi@unimib.it>
## Author: Matteo Caldana <matteo.caldana@polimi.it>

# Default values
name=""
email=""

# Parse arguments
while [[ "$#" -gt 0 ]]; do
    case $1 in
    --name)
        name="$2"
        shift
        ;;
    --email)
        email="$2"
        shift
        ;;
    *)
        echo "Unknown parameter passed: $1"
        exit 1
        ;;
    esac
    shift
done

if [ -z "$name" ]; then
    echo "Try to get name from git config"
    name=$(git config user.name)
fi
if [ -z "$email" ]; then
    echo "Try to get email from git config"
    email=$(git config user.email)
fi

if [ -z "$name" ]; then
    echo "Name is not set. Please set it using 'git config --global user.name \"Your Name\"'"
    exit 1
fi
if [ -z "$email" ]; then
    echo "Email is not set. Please set it using 'git config --global user.email \"Your Email\"'"
    exit 1
fi

echo "============================================"
echo "Running with the following developer values:"
echo "Name: $name"
echo "Email: $email"
echo "============================================"

export VULPESDEVELOPERNAME=$name
export VULPESDEVELOPEREMAIL=$email

git config --global safe.directory '*' --add
basedir=$(git rev-parse --show-toplevel)

# Define the array of file extensions and directories to search for
extensions=(".cpp" ".hpp" ".sh")
directories=("vulpes" "doc" "test" "examples" "ci" ".github")

# Initialize the find command with the search directories
find_cmd="find"
for dir in "${directories[@]}"; do
    find_cmd+=" $basedir/$dir"
done
find_cmd+=" -type f \\( "

# Loop through the extensions array to build the name conditions
for ext in "${extensions[@]}"; do
    find_cmd+=" -o -name '*$ext'"
done

# Remove the initial '-o' from the command
find_cmd=${find_cmd/-o /}

# Add the -exec part to run the script for each file found
find_cmd="${find_cmd} \\) -exec ${basedir}/ci/format_checks/fix_file.sh {} \;"

# Execute the find command
echo "Running the following command:"
echo $find_cmd
eval $find_cmd

cd "$basedir"
if git diff --quiet && git diff --cached --quiet; then
    echo "No changes detected."
    exit 0
else
    echo "Changes detected."
    exit 1
fi
