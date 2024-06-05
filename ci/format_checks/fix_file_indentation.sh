#!/bin/bash
## ---------------------------------------------------------------------
## Copyright (C) 2024 - 2024 by the vulpes authors.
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
## MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
## General Public License for more details.
##
## You should have received a copy of the GNU General Public License
## along with vulpes.  If not, see <http://www.gnu.org/licenses/>.
## ---------------------------------------------------------------------

# Author: Franco Dassi <franco.dassi@unimib.it>
# Author: Matteo Caldana <matteo.caldana@polimi.it>

filenamein="$1"
basedir=$(git rev-parse --show-toplevel)

extension="${filenamein##*.}"

if [ "$extension" == "cpp" ] || [ "$extension" == "hpp" ]; then
    clang-format-18 -style=file:$basedir/.clang-format --Werror -i ${filenamein}
    exit 0
fi

# TODO: fix formatting options and install in docker requirements
if [ "$extension" == "sh" ]; then
    shfmt -w -i 4 ${filenamein}
    exit 0
fi

if [ "$extension" == "txt" ]; then
    cmake-format -i ${filenamein}
    exit 0
fi

if [ "$extension" == "yml" ]; then
    yq eval -i . ${filenamein}
    exit 0
fi

