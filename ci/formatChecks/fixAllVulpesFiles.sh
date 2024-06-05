#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2024 by the vulpes authors.
##
## This file is part of vulpes.
##
## vulpes is free software; you can redistribute it and/or modify
## it under the terms of the GNU Lesser General Public License as published by
## the Free Software Foundation, either version 3 of the License, or
## (at your option) any later version.
##
## vulpes is distributed in the hope that it will be useful,
## but WITHOUT ANY WARRANTY; without even the implied warranty of
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
## Lesser General Public License for more details.
##
## You should have received a copy of the GNU Lesser General Public License
## along with vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

# Author: Franco Dassi <franco.dassi@unimib.it>.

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

BASEDIR=$(git rev-parse --show-toplevel)
echo "$BASEDIR"
ls ../../vulpes/*/*.* | xargs -i bash -c "echo ${BASEDIR}/ci/formatChecks/{}; v1={}" | xargs -n 1 ./fixAVulpesFile.sh
ls ../../test/*/*.* | xargs -i bash -c "echo ${BASEDIR}/ci/formatChecks/{}; v1={}" | xargs -n 1 ./fixAVulpesFile.sh
