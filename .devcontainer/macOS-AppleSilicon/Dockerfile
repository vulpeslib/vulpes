# syntax=docker/dockerfile:1

# Vulpes experimental development environment for Apple Silicon / Rosetta.
# Equivalent to the official "dev" stage, with PSM2 rebuilt without AVX.
# Ubuntu 24.04 tar is used for PSM2 packaging and retained in
# /usr/local/bin/tar for VS Code Server and other archive extraction under Rosetta.
# This Dockerfile is independent of the CI images.

# Authors: Francesco Rosnati, Stefano Dall'Oglio, Nicola De March

FROM ubuntu:26.04

# ============================================================
# BASE - Operating system and common dependencies
# ============================================================

RUN apt-get update && apt-get upgrade -y \
    && apt-get install -y git

# ============================================================
# BUILD - Compilers, build tools and numerical libraries
# ============================================================

ENV CC=gcc-14 \
    CXX=g++-14 \
    OMPI_CC=gcc-14 \
    OMPI_CXX=g++-14

RUN apt-get install -y --no-install-recommends \
    gcc-14 g++-14 make cmake python3 wget lcov xsltproc \
    openmpi-bin libopenmpi-dev libopenblas-dev \
    libhypre-dev petsc-dev \
    libgmp-dev libscotchparmetis-dev \
    vtk9 libvtk9-dev \
    libboost-dev libboost-serialization-dev \
    libhdf5-dev hdf5-tools

# ============================================================
# QUALITY - Formatting and static analysis
# ============================================================

RUN apt-get install -y \
    clang-tidy-18 clang-format-18 \
    cppcheck shfmt python3-pip

RUN pip3 install cmakelang --break-system-packages

# ============================================================
# DOCS - Documentation tools
# ============================================================

RUN apt-get install -y \
    doxygen pdf2svg graphviz

# ============================================================
# DEV - Additional development tools
# ============================================================

RUN apt-get install -y \
    build-essential xterm

# ============================================================
# PSM2 NOAVX - Apple Silicon / Rosetta compatibility workaround
#
# Rebuild the Ubuntu PSM2 package while preserving its ABI.
#
# 1. Disable AVX, AVX2 and AVX512 compiler flags.
# 2. Retain SSE4.2 for CRC32 intrinsics.
# 3. Replace the AVX 256-bit copy routine with its SSE2 fallback.
#
# OpenMPI, PETSc, Eigen and Vulpes remain unchanged.
# Related Debian bug: #1138764
# Related Ubuntu tar bug: https://bugs.launchpad.net/bugs/2166326
# ============================================================

# Enable source repositories and install packaging tools.

RUN sed -i 's/^Types: deb$/Types: deb deb-src/' \
    /etc/apt/sources.list.d/ubuntu.sources \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
        dpkg-dev debhelper patch binutils fakeroot

RUN <<'SH'
set -eu

# Obtain an isolated, security-updated tar from Ubuntu 24.04.
# Use a separate APT source list and index directory: do not mix the
# Ubuntu 24.04 repositories with the system repositories.
# The Ubuntu 26.04 tar cannot extract some archives under Rosetta.
# Extract only the compatible executable to stdout to avoid that bug.

(
set -eu

mkdir -p /tmp/tar-compat/lists /tmp/tar-compat/bin
cd /tmp/tar-compat

printf '%s\n' 'deb http://archive.ubuntu.com/ubuntu noble-security main' > noble.list

apt_noble() {
    apt-get \
        -o Dir::Etc::sourcelist=/tmp/tar-compat/noble.list \
        -o Dir::Etc::sourceparts=- \
        -o Dir::State::lists=/tmp/tar-compat/lists \
        "$@"
}

apt_noble update
apt_noble download tar/noble-security

set -- tar_*.deb
test "$#" -eq 1
# Use two commands so that any error in either command fails the build.
dpkg-deb --fsys-tarfile "$1" > data.tar
/usr/bin/tar -xOf data.tar ./usr/bin/tar > bin/tar
chmod +x bin/tar
bin/tar --version
rm -f data.tar "$1"
)

# Download the exact PSM2 version used in our Linux experiment.

(
set -eu

test "$(dpkg --print-architecture)" = "amd64"

PSM2_VERSION=$(dpkg-query -W -f='${Version}' libpsm2-2)

echo "Installed PSM2 version: ${PSM2_VERSION}"

# The patch has been prepared for this specific version.
test "${PSM2_VERSION}" = "11.2.185-2.1build1"

apt-get build-dep -y "libpsm2=${PSM2_VERSION}"

mkdir -p /tmp/psm2-noavx
cd /tmp/psm2-noavx

PATH="/tmp/tar-compat/bin:$PATH" \
    apt-get source "libpsm2=${PSM2_VERSION}"
)

# Apply the three modifications validated during the Apptainer experiment.

(
set -eu

cd /tmp/psm2-noavx/libpsm2-11.2.185

python3 - <<'PY'
import pathlib
Path = pathlib.Path

# Disable AVX while retaining SSE4.2.
p = Path("buildflags.mak")
s = p.read_text()

start = s.index("# test if compiler supports 32B")
end = s.index("# This support is dynamic at runtime", start)

s = s[:start] + """
override PSM_AVX512 :=
BASECFLAGS += -msse4.2 -mno-avx -mno-avx2 -mno-avx512f

""" + s[end:]

p.write_text(s)
print("PSM2 compiler flags patched successfully")

# Replace the AVX block-copy implementation with the SSE2 fallback.
p = Path("opa/opa_dwordcpy-x86_64.c")
s = p.read_text()

start = s.index("void hfi_pio_blockcpy_256(")
end = s.index("void hfi_pio_blockcpy_128(", start)

s = s[:start] + """
void hfi_pio_blockcpy_128(
    volatile uint64_t *dest,
    const uint64_t *src,
    uint32_t nblock);

void hfi_pio_blockcpy_256(
    volatile uint64_t *dest,
    const uint64_t *src,
    uint32_t nblock)
{
    hfi_pio_blockcpy_128(dest, src, nblock);
}

""" + s[end:]

p.write_text(s)
print("PSM2 SSE2 fallback patched successfully")
PY
)

# Build and install the modified PSM2 package.
# The original system library is replaced directly.

(
set -eu

export LC_ALL=C
# dpkg-buildpackage and its child tools must use the compatible tar.
export PATH="/tmp/tar-compat/bin:$PATH"

cd /tmp/psm2-noavx/libpsm2-11.2.185

dpkg-buildpackage -us -uc -b -j2

cd ..

dpkg -i libpsm2-2_11.2.185-2.1build1_amd64.deb

ldconfig
)

# Keep the Ubuntu 24.04 tar as the default for compatibility with Rosetta.
# Preserve the original Ubuntu 26.04 tar in /usr/bin/tar.
install -m 755 /tmp/tar-compat/bin/tar /usr/local/bin/tar

# Remove temporary build files.
rm -rf /tmp/tar-compat /tmp/psm2-noavx
SH

# ============================================================
# VALIDATION - Static and runtime checks
# ============================================================

COPY test/mpi_test.c /tmp/vulpes-mpi-test.c

RUN <<'SH'
set -eu

PSM2_LIB=/usr/lib/x86_64-linux-gnu/libpsm2.so.2

mkdir -p /usr/local/share/vulpes

# Verify that the compatible tar is selected by PATH and can extract
# a gzip-compressed archive containing nested directories.
test "$(command -v tar)" = /usr/local/bin/tar
TAR_TEST_DIR=$(mktemp -d)
mkdir -p "${TAR_TEST_DIR}/src/nested/deeper" "${TAR_TEST_DIR}/dst"
printf '%s\n' 'Vulpes tar compatibility test' > "${TAR_TEST_DIR}/src/nested/deeper/test.txt"
tar -czf "${TAR_TEST_DIR}/test.tar.gz" -C "${TAR_TEST_DIR}/src" nested
tar -xzf "${TAR_TEST_DIR}/test.tar.gz" -C "${TAR_TEST_DIR}/dst"
cmp "${TAR_TEST_DIR}/src/nested/deeper/test.txt" \
    "${TAR_TEST_DIR}/dst/nested/deeper/test.txt"
rm -rf "${TAR_TEST_DIR}"
echo "tar compatibility check passed"

# Record the checksum of the modified library.
sha256sum "${PSM2_LIB}" \
    > /usr/local/share/vulpes/psm2-sha256.txt

# Check for remaining AVX instruction mnemonics.
objdump -d --no-show-raw-insn "${PSM2_LIB}" \
    > /tmp/psm2-disassembly.txt

awk '$2 ~ /^v[a-z0-9]+$/ && $2 !~ /^(verr|verw)$/' \
    /tmp/psm2-disassembly.txt \
    > /usr/local/share/vulpes/psm2-avx-report.txt

if [ -s /usr/local/share/vulpes/psm2-avx-report.txt ]; then
    echo "ERROR: Potential AVX instructions detected"
    cat /usr/local/share/vulpes/psm2-avx-report.txt
    exit 1
fi

echo "PSM2 static NOAVX check passed"

# Reproduce the original minimal SIGILL test.
ulimit -c 0

timeout 15s python3 -c \
    'import ctypes; ctypes.CDLL("libpsm2.so.2"); print("PSM2 LOAD OK")'

# Verify that OpenMPI also loads successfully.
timeout 15s python3 -c \
    'import ctypes; ctypes.CDLL("libmpi.so"); print("MPI LOAD OK")'

# Record MPI dynamic dependencies.
MPI_LIB="$(mpicc --showme:libdirs | cut -d' ' -f1)/libmpi.so"

ldd "${MPI_LIB}" \
    > /usr/local/share/vulpes/mpi-dependencies.txt

grep psm2 /usr/local/share/vulpes/mpi-dependencies.txt

# Verify MPI_Init, two ranks and MPI_Finalize with the installed library.
mpicc /tmp/vulpes-mpi-test.c -o /tmp/vulpes-mpi-test
timeout 30s mpirun --allow-run-as-root --oversubscribe -np 2 \
    /tmp/vulpes-mpi-test > /tmp/vulpes-mpi-test.log
cat /tmp/vulpes-mpi-test.log
grep -Fx 'Rank 0 of 2: OK' /tmp/vulpes-mpi-test.log
grep -Fx 'Rank 1 of 2: OK' /tmp/vulpes-mpi-test.log

echo "PSM2 NOAVX and MPI validation completed successfully"
SH

# ============================================================
# CLEANUP - Remove temporary build files
# ============================================================

RUN rm -rf /tmp/vulpes-mpi-test.c \
    /tmp/vulpes-mpi-test \
    /tmp/vulpes-mpi-test.log \
    /tmp/psm2-disassembly.txt \
    /var/lib/apt/lists/*

# ============================================================
# ENVIRONMENT - Runtime configuration
# ============================================================

ENV OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

LABEL description="Vulpes development environment with NOAVX PSM2"