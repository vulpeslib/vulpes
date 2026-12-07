#!/bin/sh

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

## Author: Francesco Rosnati <francesco.rosnati@polimi.it>
## Author: Matteo Caldana <matteo.caldana@polimi.it>
## Author: Pedro Peixoto <ppeixoto@usp.br>

# exit immediately in case of error
set -e

SCRIPT_NAME=$(basename "$0")
BUILD_DIR=build/
BUILD_TYPE=Debug
COVERAGE=false
VULPES_BASE="$1"

help() {
    echo "Usage: .run_tests.sh <VULPES_BASE> [options]
       -b --buildtype        build type (default: Debug)
       -c --coverage         generate coverage report
       -h --help             shows this message"
    exit 2
}

# require a positional VULPES_BASE argument
if [ -z "$VULPES_BASE" ]; then
    # call help (the function prints usage and exits)
    help
fi

## parse command line inputs
SHORT=m,b:,c,h
LONG=buildtype:,coverage,help
OPTS=$(getopt -a --n "$SCRIPT_NAME" --options $SHORT --longoptions $LONG -- "$@")
eval set -- "$OPTS"
while :; do
    case "$1" in
    -b | --buildtype)
        BUILD_TYPE=$2
        shift 2
        ;;
    -c | --coverage)
        COVERAGE=true
        shift 1
        ;;
    -h | --help)
        help
        ;;
    --)
        shift
        break
        ;;
    *)
        echo "Unexpected option: $1"
        help
        ;;
    esac
done

echo "Running with the following configuration:"
echo "VULPES_BASE:    $VULPES_BASE"
echo "BUILD_TYPE:     $BUILD_TYPE"
echo "COVERAGE:       $COVERAGE"

RUN_DIR=$VULPES_BASE/$BUILD_DIR

if [ "$BUILD_TYPE" != "Debug" ] && [ "$COVERAGE" = true ]; then
    echo "Error: Coverage can only be generated for Debug build type."
    exit 1
fi

compile_options=""
if [ "$COVERAGE" = true ]; then
    compile_options="$compile_options -DCoverage=ON"
fi
if [ "$BUILD_TYPE" = "Debug" ]; then
    compile_options="$compile_options -DAsan=ON"
fi

# clean workspace
rm -rf ${RUN_DIR} && mkdir ${RUN_DIR}
# compile
cd ${RUN_DIR} && cmake $VULPES_BASE -DCMAKE_BUILD_TYPE=$BUILD_TYPE -DWError=ON $compile_options
if [ "$COVERAGE" = true ]; then
    make tests
else
    make
fi

# run tests with specified options
rm -rf "${RUN_DIR}/test_coverage"
if [ "$COVERAGE" = true ]; then
    lcov --directory ${RUN_DIR} --zerocounters --ignore-errors inconsistent,mismatch
fi

cd ${RUN_DIR}

# Debug tests run with ASan/LSan enabled. OpenMPI's memory patcher
# conflicts with ASan, and some MPI libraries report independently verified leaks.
# Keep these settings to avoid false CI failures; see .github/lsan.supp.
if [ "$BUILD_TYPE" = "Debug" ]; then
    OMPI_MCA_memory='^patcher' \
        ASAN_OPTIONS='detect_leaks=1' \
        LSAN_OPTIONS="suppressions=${VULPES_BASE}/.github/lsan.supp" \
        ctest --output-on-failure
else
    ctest --output-on-failure
fi

xml_files=$(find "$RUN_DIR" -type f -name "test_*.xml" | xargs)
python3 $VULPES_BASE/test/merge_results.py $xml_files -o ${RUN_DIR}/gtest_results.xml

# post process results
if [ "$COVERAGE" = true ]; then
    echo "Generate coverage report"
    lcov --capture \
        --directory "${RUN_DIR}/CMakeFiles" \
        --gcov-tool gcov-14 \
        --output-file "${RUN_DIR}/test_coverage.info" \
        --ignore-errors inconsistent,mismatch,empty
    echo "Generate website"
    genhtml ${RUN_DIR}/test_coverage.info --output ${RUN_DIR}/test_coverage --exclude /usr --exclude thirdparty --ignore-errors corrupt,inconsistent

    echo "Transform gtest results to html"
    xsltproc ${VULPES_BASE}/doc/gtest2html.xslt ${RUN_DIR}/gtest_results.xml >${RUN_DIR}/gtest_results.html
    echo "Extract results in temporary files"
    sed -n '/<body>/,/<\/body>/p' ${RUN_DIR}/gtest_results.html | sed '1d;$d' >${RUN_DIR}/gtest_body.html
    sed -n '/<style type="text\/css">/,/<\/style>/p' ${RUN_DIR}/gtest_results.html >${RUN_DIR}/gtest_style.html
    echo "Insert gtest results into coverage report"
    sed -i "/<\/body>/r ${RUN_DIR}/gtest_body.html" ${RUN_DIR}/test_coverage/index.html
    sed -i "/<\/head>/r ${RUN_DIR}/gtest_style.html" ${RUN_DIR}/test_coverage/index.html
fi
