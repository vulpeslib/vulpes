![Vulpes Logo](./doc/logo/vulpes_logo_1280.png)

---

![Docker workflow](https://github.com/vulpeslib/vulpes/actions/workflows/build-publish-docker-image.yml/badge.svg)
![Doc workflow](https://github.com/vulpeslib/vulpes/actions/workflows/build-publish-docs.yml/badge.svg)
![Format workflow](https://github.com/vulpeslib/vulpes/actions/workflows/run-format-checks.yml/badge.svg)
![Static workflow](https://github.com/vulpeslib/vulpes/actions/workflows/run-static-checks.yml/badge.svg)
![Test Debug workflow](https://github.com/vulpeslib/vulpes/actions/workflows/run-tests-debug.yml/badge.svg)
![Test Release workflow](https://github.com/vulpeslib/vulpes/actions/workflows/run-tests-release.yml/badge.svg)

**Vulpes** (a **V**ersatile and parallel comp**U**tational **L**ibrary for high-order discontinuous **P**olytopal **E**lement **S**imulations) is an open-source, general-purpose library for the numerical solution of multiphysics and multiscale differential problems with discontinuous finite element methods on polytopal meshes.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24977270.svg)](https://doi.org/10.5281/zenodo.24977270)

## Get started

Vulpes is written in C++ and aims to be lightweight, general and highly scalable.
To get started, see the documentation [site](https://vulpeslib.github.io/doc/) and the [Install & Build](https://vulpeslib.github.io/doc/installation_instruction.html) instructions.

See [Dependency versions](DEPENDENCIES.md) for the Vulpes 1.0.0 development environment.

## Contribute

The Vulpes team welcomes contributions at all levels: bugfixes, code improvements, simplifications, improved documentation, new examples and so on. The public repository distributes official releases, while active development takes place in a private repository. If you plan on contributing to Vulpes, contact the Vulpes team to request access to the private development repository and check out our [Developer's guide](https://vulpeslib.github.io/doc/developers_guide.html).

## The research group

<img src="./doc/logo/nemesis_logo.png" width="300">

Vulpes is developed at MOX - Laboratory for Modeling and Scientific Computing, Department of Mathematics, Politecnico di Milano, as part of the research activities conducted within the [ERC Synergy Grant NEMESIS](https://erc-nemesis.eu). 

VULPES principal developers are:

- Francesco Daniele <francesco.daniele@polimi.it>
- Nicola De March <nicola.demarch@polimi.it>
- Ivan Fumagalli <ivan.fumagalli@polimi.it>
- Caterina Beatrice Leimer Saglio <caterinabeatrice.leimer@polimi.it>
- Ilario Mazzieri <ilario.mazzieri@polimi.it>
- Stefano Pagani <stefano.pagani@polimi.it>
- Pedro Peixoto <ppeixoto@usp.br>
- Francesco Rosnati <francesco.rosnati@polimi.it>

VULPES former developer is:

- Matteo Caldana <matteo.caldana@polimi.it>
  

The Principal Investigator of the Politecnico di Milano node of the NEMESIS project is [Paola F. Antonietti](https://antonietti.faculty.polimi.it)
  
We also acknowledge the contribution of

- the University of Milano-Bicocca node of the NEMESIS project to the development of Vulpes: Lourenço Beirão da Veiga <lourenco.beirao@unimib.it>, PI of the University of Milano-Bicocca NEMESIS node, and Franco Dassi <franco.dassi@unimib.it>
- Samuele Vincenzo Angelone, Politecnico di Milano <samuelevincenzo.angelone@mail.polimi.it>
- Francesco Barrale, Politecnico di Milano <francesco.barrale@mail.polimi.it>
- Emanuele Caruso, Politecnico di Milano <emanuele1.caruso@mail.polimi.it>
- Andrea Cassarà, Politecnico di Milano <andrea.cassara@mail.polimi.it>

<sup><sub>*This work received funding from the European Union (ERC SyG, NEMESIS, project number 101115663). Views and opinions expressed are, however, those of the authors only and do not necessarily reflect those of the European Union or the European Research Council Executive Agency. Neither the European Union nor the granting authority can be held responsible for them.*</sub></sup>

## Licence and third-party libraries

Vulpes is distributed under the GNU General Public License v3.0 or later (see [LICENSE](LICENSE)).
The libraries below keep their own licences. Except for the adapted SciPy code, they are git submodules in `thirdparty/`, with the licence in each submodule.

| Library | Use in Vulpes | Licence |
|---|---|---|
| [Eigen](https://gitlab.com/libeigen/eigen) | dense linear algebra | MPL-2.0 |
| [JSON for Modern C++](https://github.com/nlohmann/json) | parameter files | MIT |
| [Triangle](https://www.cs.cmu.edu/~quake/triangle.html), modified copy ([fork](https://github.com/MatteoCaldana/triangle)) | 2D tessellation, compiled into `libvulpes` | Triangle licence (free for private, research and institutional use, commercial distribution only by arrangement with the author, see `thirdparty/triangle/README`) |
| [TetGen](https://wias-berlin.de/software/tetgen/), [fork](https://github.com/MatteoCaldana/tetgen) | 3D tessellation, compiled into `libvulpes` | AGPL-3.0-or-later, or a commercial licence from WIAS |
| [Voro++](https://math.lbl.gov/voro++/), [fork](https://github.com/MatteoCaldana/voronoi) | Voronoi mesh generation, compiled into `libvulpes` | BSD-3-Clause (LBNL) |
| [Qhull](http://www.qhull.org) | submodule only, not built (see `CMakeLists.txt`) | Qhull licence |
| [SciPy](https://scipy.org) cKDTree | k-d tree, adapted in `vulpes/datastructure/ckdtree` | BSD-3-Clause (see the `LICENSE` in that folder) |
| [MathPresso](https://github.com/kobalicek/mathpresso) and [AsmJit](https://github.com/asmjit/asmjit) | expression parser | Zlib |
| [GoogleTest](https://github.com/google/googletest) | tests only | BSD-3-Clause |
| [cpplint](https://github.com/cpplint/cpplint) | style checks only | BSD-3-Clause |

At configure time CMake also downloads [LibTorch](https://pytorch.org) (BSD-3-Clause), used by the GNN agglomeration.
The other dependencies (PETSc, VTK, Boost, GMP, MPI, PT-Scotch, HDF5) come from the system and are not distributed with Vulpes.
The Lake Como polygon in `examples/data/polygons` comes from [HydroLAKES](https://www.hydrosheds.org/hydrolakes) (CC BY 4.0; Messager et al., Nature Communications 7: 13603, 2016).

Triangle and TetGen are compiled into `libvulpes`, so their terms apply to every binary built from Vulpes.
Commercial use requires an arrangement with the author of Triangle, and TetGen is used under the AGPL unless a commercial licence is obtained from WIAS.
