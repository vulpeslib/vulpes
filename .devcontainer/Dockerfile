FROM ubuntu:24.04

# TODO: libopenblas-dev has many different versions
RUN apt-get update && apt-get upgrade \
    && apt-get install -y build-essential cmake git \
    && apt-get install -y clang-tidy-18 clang-format-18 \
    && apt-get install -y openmpi-bin libopenmpi-dev libopenblas-dev \
    && apt-get install -y libhypre-dev petsc-dev \
    && apt-get install -y cppcheck \
    && apt-get install -y doxygen \
    && apt-get install -y pdf2svg \
    && apt-get install -y graphviz \ 
    && rm -rf /var/lib/apt/lists/*

