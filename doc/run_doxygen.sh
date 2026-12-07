#!/bin/bash

## ----------------------------------------------------------------------
##
## Copyright (C) 2024 - 2026 by the Vulpes authors.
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
## along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
##
## ----------------------------------------------------------------------

## Author: Matteo Caldana <matteo.caldana@polimi.it>

# usage: ./run_doxygen.sh <vulpes home dir>

vulpes_base="$1"
vulpes_version=$(cat $vulpes_base/VERSION.vulpes)
doxygen_out=$vulpes_base/doc/

echo "VULPES_BASE:    $vulpes_base"
echo "VULPES_VERSION: $vulpes_version"
echo "DOXY_OUT:       $doxygen_out"

cat $vulpes_base/doc/Doxyfile |
    sed "s|@VULPES_BASE@|$vulpes_base|g" |
    sed "s|@VULPES_VERSION@|$vulpes_version|g" |
    sed "s|@DOXY_OUT@|$doxygen_out|g" |
    doxygen -

# Doxygen does not copy images referenced through raw <img> tags:
# copy the tutorial figures next to the generated pages.
cp -r $vulpes_base/doc/tutorials/figs $doxygen_out/html/
# The main page includes sections of README.md: copy the images they
# reference (./doc/logo/...) so that the relative paths resolve.
mkdir -p $doxygen_out/html/doc
cp -r $vulpes_base/doc/logo $doxygen_out/html/doc/
