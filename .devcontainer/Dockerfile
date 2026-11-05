FROM ubuntu:25.04

# 1. Evita prompt interattivi durante l'installazione
ENV DEBIAN_FRONTEND=noninteractive

# 2. Forza IPv4 e ottimizza i repository di Ubuntu 25.04 per evitare rallentamenti su WSL2
RUN echo 'Acquire::ForceIPv4 "true";' > /etc/apt/apt.conf.d/99force-ipv4 && \
    sed -i 's|http://archive.ubuntu.com/ubuntu/|http://azure.archive.ubuntu.com/ubuntu/|g' /etc/apt/sources.list.d/ubuntu.sources && \
    sed -i 's|http://security.ubuntu.com/ubuntu/|http://azure.archive.ubuntu.com/ubuntu/|g' /etc/apt/sources.list.d/ubuntu.sources

# 3. Unifica l'installazione dei pacchetti in un unico layer
RUN apt-get update && apt-get upgrade -y && \
    apt-get install -y --no-install-recommends \
        build-essential \
        python3-pip \
        wget \
        cmake \
        git \
        lcov \
        clang-tidy-18 \
        clang-format-18 \
        openmpi-bin \
        libopenmpi-dev \
        libopenblas-dev \
        libhypre-dev \
        petsc-dev \
        libgmp-dev \
        libscotchparmetis-dev \
        vtk9 \
        libvtk9-dev \
        libboost-dev \
        libboost-serialization-dev \
        cppcheck \
        doxygen \
        pdf2svg \
        graphviz \
        xsltproc \
        shfmt \
        xterm \
        libhdf5-dev \
        hdf5-tools && \
    rm -rf /var/lib/apt/lists/*

# 4. Installazione pacchetti Python
RUN pip3 install cmakelang pandas matplotlib --break-system-packages