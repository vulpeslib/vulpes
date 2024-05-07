#!/bin/bash

vulpes_base="$1"
vulpes_version=$(cat $vulpes_base/VERSION)
doxygen_out=$vulpes_base/doc/

echo "VULPES_BASE:    $vulpes_base"
echo "VULPES_VERSION: $vulpes_version"
echo "DOXY_OUT:       $doxygen_out"

cat $vulpes_base/doc/Doxyfile | \
  sed "s|@VULPES_BASE@|$vulpes_base|g" | \
  sed "s|@VULPES_VERSION@|$vulpes_version|g" | \
  sed "s|@DOXY_OUT@|$doxygen_out|g" | \
  doxygen -