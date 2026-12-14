# Vulpes – macOS with Apple Silicon (M-series)

Dedicated development container for Apple Silicon Macs. It runs Linux AMD64
under Rosetta and rebuilds PSM2 without AVX instructions. An Ubuntu 24.04 `tar`
is used during PSM2 packaging and installed in `/usr/local/bin/tar` to work
around the Rosetta archive extraction issue (Ubuntu bug #2166326), including
VS Code Server installation. The original Ubuntu 26.04 `/usr/bin/tar` is
preserved. The image build automatically checks archive extraction with nested
directories, PSM2 loading and MPI execution with two ranks.

Authors: Francesco Rosnati, Stefano Dall'Oglio, Nicola De March

## Setup

1. Install [Docker Desktop for Apple Silicon](https://docs.docker.com/desktop/setup/install/mac-install/).
2. Install [VS Code](https://code.visualstudio.com/).
3. Start Docker Desktop before opening VS Code.
4. In Docker Desktop settings, select the Apple Virtualization framework and
   enable Rosetta for x86_64/amd64 emulation. Apply the settings if needed.
5. Open the Vulpes repository root in VS Code.
6. Install the Dev Containers extension.
7. Press `Cmd+Shift+P`.
8. Select `Dev Containers: Reopen in Container`.
9. Select `Vulpes Environment - macOS Apple Silicon`.
10. Wait for the container build to complete.

The configuration is provided in `.devcontainer/macOS-AppleSilicon/`.
No manual library installation or local devcontainer configuration is required.

Run the following optional verification steps in a terminal inside the container.

## 1. Verify PSM2

```bash
python3 -c 'import ctypes; ctypes.CDLL("libpsm2.so.2"); print("PSM2 OK")'
```

Expected output:

```text
PSM2 OK
```

## 2. Verify MPI

From the repository root:

```bash
mpicc .devcontainer/macOS-AppleSilicon/test/mpi_test.c -o /tmp/vulpes-mpi-test
mpirun --oversubscribe -np 2 /tmp/vulpes-mpi-test
```

Expected output (order may vary):

```text
Rank 0 of 2: OK
Rank 1 of 2: OK
```

## 3. Build and test Vulpes

From the repository root:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j2
ctest --test-dir build -j2 --output-on-failure
```

If the build runs out of memory, resume with `cmake --build build -j1`.

All tests are expected to pass.

## Support

For support, contact [Francesco Rosnati](mailto:francesco.rosnati@polimi.it).
