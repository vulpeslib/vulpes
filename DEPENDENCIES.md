# Vulpes 1.0.0 — Dependencies

The following dependencies and versions describe the reference development environment for Vulpes 1.0.0 as of December 8, 2026. They are provided for reference and reproducibility and do not necessarily represent strict version requirements.

## Build and library dependencies

| Dependency | Version | Notes |
|---|---|---|
| Operating system | Ubuntu 26.04.1 LTS | Linux x86_64; Ubuntu 26.04 base image |
| GCC / G++ | 14.3.0 | C++23 |
| CMake / CTest | 4.2.3 | CMake ≥ 3.20 |
| GNU Make | 4.4.1 | CMake selects `gmake` |
| pkgconf | 2.5.1 | PETSc package discovery |
| Open MPI | 5.0.10 | MPI C++ interface |
| PETSc | 3.24.4 | Real scalar build |
| GMP | 6.3.0 | C and C++ interfaces |
| Scotch / PT-Scotch | 7.0.11 | Includes ParMETIS compatibility library (`ptscotchparmetisv3`) |
| VTK | 9.5.2 | Includes parallel and MPI components |
| HDF5 | 1.14.6 | Serial variant; C, C++ and high-level components |
| Boost.Serialization | 1.90.0 | Boost ≥ 1.83.0; tests and examples |
| OpenBLAS | 0.3.32 | PETSc dependency |
| hypre | 3.0.0 | PETSc dependency |
| LibTorch | 2.6.0+cpu | Shared libraries, C++11 ABI, automatically downloaded by CMake if absent |

Dependency configuration is available in:

- [CMakeLists.txt](CMakeLists.txt)
- [LibTorch.cmake](cmake/LibTorch.cmake)
- [Dockerfile](.devcontainer/Dockerfile)
- [Apptainer definition](.apptainer/vulpes.def)

## Git submodules

The following dependencies are pinned to specific Git revisions.

| Dependency | Commit | Notes |
|---|---|---|
| Eigen | `8e4797178941bf76e2df0ac7c50b764ec5e54c31` | Version 3.4.90; header-only linear algebra |
| nlohmann/json | `8c391e04fe4195d8be862c97f38cfe10e2a3472e` | JSON headers |
| Voro++ | `4082711162a4e66008f3d97ab3de1d5409846e89` | 2D and 3D Voronoi tessellation |
| Triangle | `bb5b32ce5ad4f6f59f1cacbb1a797f4ebb689b21` | Triangulation |
| TetGen | `43768f40a9a9629110d992cd373de525dd80101e` | Tetrahedral mesh generation |
| MathPresso | `ddb9a69de8791c47ea882972934398566666a553` | Statically built expression evaluator |
| AsmJit | `f8e7f67b015cb39859f88020183ffb557edf4b8e` | MathPresso dependency |
| GoogleTest | `2d16ed055d09c3689d44b272adc097393de948a0` | Version 1.14.0; testing framework |
| cpplint | `80e97a67b2a10643d764dad98cde723f8dd1f1cf` | Code linting |
| Qhull | `d1c2fc0caa5f644f3a0f220290d4a868c68ed4f6` | Tag `v8.1-alpha6`; build disabled |

## Development tools

### General development and coverage

| Tool | Version |
|---|---|
| build-essential | 12.12ubuntu2.26.04.2 |
| Git | 2.53.0 |
| Python | 3.14.3 |
| pip | 25.1.1 |
| Wget | 1.25.0 |
| LCOV | 2.4 |
| xsltproc | 1.1.45 |
| xterm | 407 |

### Formatting and static analysis

| Tool | Version |
|---|---|
| clang-format | 18.1.8 |
| clang-tidy | 18.1.8 |
| Cppcheck | 2.19.0 |
| shfmt | 3.12.0 |
| cmakelang | 0.6.13 |

### Documentation

| Tool | Version |
|---|---|
| Doxygen | 1.15.0 |
| Graphviz | 14.1.2 |
| pdf2svg | 0.2.4 |

---

Versions were obtained from installed packages, executable version information, Git revisions, shared library dependencies and the generated CMake Debug configuration. Compilation and test execution were not part of this dependency inventory.