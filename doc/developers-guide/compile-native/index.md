# Native cluster compile

This guide describes how to build Vulpes directly on an HPC cluster, without Docker or Apptainer. Available software and installation procedures vary between clusters; consult your HPC provider's documentation for system-specific instructions.

## Dependencies

Vulpes requires a C++23 compiler, CMake, and the following libraries:

- MPI
- PETSc
- VTK with MPI support (`ParallelMPI`)
- PT-Scotch (including `ptscotchparmetisv3`)
- GMP
- HDF5
- Boost (version 1.83 or newer, with Serialization)

Additional dependencies are included in the repository as submodules or managed by CMake.

If any dependency is missing, consult its official installation instructions:

- [PETSc](https://petsc.org/release/install/)
- [VTK](https://docs.vtk.org/en/latest/build_instructions/index.html)
- [Boost](https://www.boost.org/)
- [Scotch](https://www.labri.fr/perso/pelegrin/scotch/)
- [HDF5](https://www.hdfgroup.org/solutions/hdf5/)

Make sure that MPI-dependent libraries use compatible MPI implementations and compiler toolchains.

## Using environment modules or Spack

Many HPC systems provide dependencies through environment modules:

```bash
module avail
module list
```

Load the appropriate compiler, MPI implementation, and libraries according to your cluster's documentation.

If Spack is available, you can inspect and load packages using:

```bash
spack find
spack find --loaded
spack load petsc
```

See the [Spack documentation](https://spack.readthedocs.io/en/latest/) for more information.

## Configuring library paths

CMake normally discovers libraries installed in standard system locations or made available through modules.

For dependencies installed in a custom prefix, specify `CMAKE_PREFIX_PATH`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$HOME/local"
```

`CMAKE_PREFIX_PATH` should contain installation prefixes, not individual `include` or `lib` directories.

For PETSc installations that are not found automatically, configure the appropriate environment variables:

```bash
export PETSC_DIR=/path/to/petsc
# For in-place PETSc builds only:
export PETSC_ARCH=your-petsc-architecture
```

If necessary, add PETSc's pkg-config directory to `PKG_CONFIG_PATH` and verify discovery with:

```bash
pkg-config --modversion PETSc
```

## Building and testing Vulpes

Clone the repository with its submodules:

```bash
git clone https://github.com/vulpeslib/vulpes.git --recursive
cd vulpes
```

Configure and build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
```

If using a custom installation prefix, add the `CMAKE_PREFIX_PATH` option shown above.

Run the tests:

```bash
ctest --test-dir build -j2 --output-on-failure
```

Adjust the number of parallel jobs to the resources allocated by your HPC system. Run computationally intensive builds and MPI tests within an appropriate compute allocation rather than on login nodes.

For additional compiler and build options, see [Compile options](../compile-options/index.md).