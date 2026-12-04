# Vulpes container images: one Dockerfile, five stages (docker build --target <name>).
# Each stage inherits every package of the stage it starts FROM:
#
#   base -+- build -- quality -- dev
#         `- docs
#
# CI builds and publishes build, quality and docs to ghcr.io/vulpeslib/<repo>-<target>
# (.github/workflows/build-publish-docker-image.yml) when this file changes on main.
# dev is built only locally, by the VS Code devcontainer (target "dev" in devcontainer.json).

# Common root: Ubuntu 26.04 LTS with git.
FROM ubuntu:26.04 AS base

RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y git \
    && rm -rf /var/lib/apt/lists/*

# Compile and test: compilers, CMake, MPI and the libraries Vulpes links to.
# Used by the test workflows (Debug, Release, coverage).
FROM base AS build

# GCC 14 for C, C++ and the Open MPI wrappers (suspected GCC 15 Eigen -Warray-bounds
# warnings in Release builds, see CHANGE_LOG.md).
ENV CC=gcc-14 CXX=g++-14 OMPI_CC=gcc-14 OMPI_CXX=g++-14

RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc-14 g++-14 make cmake python3 wget lcov xsltproc \
    openmpi-bin libopenmpi-dev libopenblas-dev \
    libhypre-dev petsc-dev libgmp-dev libscotchparmetis-dev \
    vtk9 libvtk9-dev libboost-dev libboost-serialization-dev \
    libhdf5-dev hdf5-tools \
    && rm -rf /var/lib/apt/lists/*

# Code quality: build plus formatters and static analysers.
# Used by the format and static-check workflows.
FROM build AS quality

RUN apt-get update && apt-get install -y \
    clang-tidy-18 clang-format-18 cppcheck shfmt python3-pip \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install cmakelang --break-system-packages

# Documentation: Doxygen and Graphviz only; starts from base, so no compilers.
# Used by the docs workflow.
FROM base AS docs

RUN apt-get update && apt-get install -y \
    doxygen pdf2svg graphviz python3 \
    && rm -rf /var/lib/apt/lists/*

# Full development environment of the VS Code devcontainer: quality plus the docs tools.
# The list below repeats the packages of build and quality, which apt skips as already
# installed; the new ones are build-essential, doxygen, pdf2svg, graphviz and xterm.
FROM quality AS dev

RUN apt-get update && apt-get install -y \
    build-essential gcc-14 g++-14 python3-pip wget cmake git lcov \
    clang-tidy-18 clang-format-18 openmpi-bin libopenmpi-dev libopenblas-dev \
    libhypre-dev petsc-dev libgmp-dev libscotchparmetis-dev \
    vtk9 libvtk9-dev libboost-dev libboost-serialization-dev cppcheck \
    doxygen pdf2svg graphviz xsltproc shfmt xterm libhdf5-dev hdf5-tools \
    && rm -rf /var/lib/apt/lists/*
