## ------------------------------------------------------------------------------
##
## Copyright (C) 2024 - 2024 by the Vulpes authors.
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
## ------------------------------------------------------------------------------

## Author: Matteo Caldana <matteo.caldana@polimi.it>

#!/bin/sh

SCRIPT_NAME=$(basename "$0")
BUILD_DIR=build/
BUILD_TYPE=Debug
MEMCHECK=false
COVERAGE=false
VULPES_BASE="$1"

help() {
    echo "Usage: .run_tests.sh <VULPES_BASE> [options]
       -m --memcheck         use valgrind to checks for memory errors
       -b --buildtype        build type (default: Debug)
       -c --coverage         generate coverage report
       -h --help             shows this message"
    exit 2
}

## parse command line inputs
SHORT=m,b:,c,h
LONG=memcheck,buildtype:,coverage,help
OPTS=$(getopt -a --n "$SCRIPT_NAME" --options $SHORT --longoptions $LONG -- "$@")
eval set -- "$OPTS"
while :; do
    case "$1" in
    -m | --memcheck)
        MEMCHECK=true
        shift 1
        ;;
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
echo "MEMCHECK:       $MEMCHECK"
echo "COVERAGE:       $COVERAGE"

RUN_DIR=$VULPES_BASE/$BUILD_DIR

if [ "$BUILD_TYPE" != "Debug" ] && [ "$COVERAGE" = true ]; then
    echo "Error: Coverage can only be generated for Debug build type."
    exit 1
fi

# clean workspace
rm -rf ${RUN_DIR} && mkdir ${RUN_DIR}
# compile
cd ${RUN_DIR} && cmake $VULPES_BASE -DCMAKE_BUILD_TYPE=$BUILD_TYPE && make

# run tests with specified options
rm -rf /workspace/vulpes/build/test_coverage
if [ "$COVERAGE" = true ]; then
    lcov --directory ${RUN_DIR} --zerocounters
fi

if [ "$MEMCHECK" = true ]; then
    ulimit -n 1024
    valgrind --leak-check=full --track-origins=yes --show-reachable=yes --show-leak-kinds=all --num-callers=50 -s ${RUN_DIR}/vulpes_tests --gtest_output=xml:${RUN_DIR}/gtest_results.xml 2>${RUN_DIR}/test_results.log
else
    ${RUN_DIR}/vulpes_tests --gtest_output=xml:${RUN_DIR}/gtest_results.xml
fi

# post process results
if [ "$COVERAGE" = true ]; then
    echo "Generate coverage report"
    lcov --directory ${RUN_DIR}/CMakeFiles/vulpes_tests.dir/ --capture --output ${RUN_DIR}/test_coverage.info
    echo "Generate website"
    genhtml ${RUN_DIR}/test_coverage.info --output ${RUN_DIR}/test_coverage --exclude /usr --exclude gtest

    if [ "$MEMCHECK" = true ]; then
        echo "Extract memory check results"
        sed -n '/HEAP SUMMARY/,$p' ${RUN_DIR}/test_results.log | sed 's/==[0-9]\+== //g' | sed 's/.*/<p>&<\/p>/' >${RUN_DIR}/memcheck_summary.txt
        echo "Insert memory check results into coverage report"
        MEMCHECK_HMTL="<center>\n<h1>Memcheck report<\/h1>\n<table width="80%" border=0 cellspacing=0 cellpadding=0>\n<tr><td class="coverFile">\n<p>SUMMARY<\/p>\n<\/td><\/tr>\n<\/table>\n<\/center>\n"
        sed -i "s/<\/body>/${MEMCHECK_HMTL}<\/body>/g" ${RUN_DIR}/test_coverage/index.html
        sed -i "/<p>SUMMARY<\/p>/r ${RUN_DIR}/memcheck_summary.txt" ${RUN_DIR}/test_coverage/index.html
    fi

    echo "Transform gtest results to html"
    xsltproc ${VULPES_BASE}/doc/gtest2html.xslt ${RUN_DIR}/gtest_results.xml >${RUN_DIR}/gtest_results.html
    echo "Extract results in temporary files"
    sed -n '/<body>/,/<\/body>/p' ${RUN_DIR}/gtest_results.html | sed '1d;$d' >${RUN_DIR}/gtest_body.html
    sed -n '/<style type="text\/css">/,/<\/style>/p' ${RUN_DIR}/gtest_results.html >${RUN_DIR}/gtest_style.html
    echo "Insert gtest results into coverage report"
    sed -i "/<\/body>/r ${RUN_DIR}/gtest_body.html" ${RUN_DIR}/test_coverage/index.html
    sed -i "/<\/head>/r ${RUN_DIR}/gtest_style.html" ${RUN_DIR}/test_coverage/index.html
fi
