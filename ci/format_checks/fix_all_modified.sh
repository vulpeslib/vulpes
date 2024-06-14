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

## Author: Franco Dassi <franco.dassi@unimib.it>
## Author: Ilario Mazzieri <ilario.mazzieri@polimi.it>
## Author: Matteo Caldana <matteo.caldana@polimi.it>

basedir=$(git rev-parse --show-toplevel)
git diff --name-only --diff-filter=d | xargs -i bash -c "echo ${basedir}/{}; v1={}" | xargs -n 1 ./fix_file.sh
