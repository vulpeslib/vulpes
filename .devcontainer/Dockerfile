FROM ubuntu:26.04

ENV CC=gcc-14 CXX=g++-14 OMPI_CC=gcc-14 OMPI_CXX=g++-14

RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y build-essential gcc-14 g++-14 python3-pip wget cmake git lcov \
    && apt-get install -y clang-tidy-18 clang-format-18 \
    && apt-get install -y openmpi-bin libopenmpi-dev libopenblas-dev \
    && apt-get install -y libhypre-dev petsc-dev \
    && apt-get install -y libgmp-dev \
    && apt-get install -y libscotchparmetis-dev \
    && apt-get install -y vtk9 libvtk9-dev \
    && apt-get install -y libboost-dev libboost-serialization-dev \
    && apt-get install -y cppcheck \
    && apt-get install -y doxygen pdf2svg graphviz \
    && apt-get install -y xsltproc \
    && apt-get install -y shfmt  \
    && apt-get install -y xterm  \
    && apt-get install -y libhdf5-dev hdf5-tools \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install cmakelang --break-system-packages
