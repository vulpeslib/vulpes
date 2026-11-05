# Open points

Known limitations, TODO markers in the code and improvements left for later.
This file is not part of the documentation site. Paths are relative to the
repository root; when an item is closed, remove it here and the TODO marker in
the code.

Last updated on 05/11/2026 by P. Peixoto.


## Numerics and correctness

- **Face Kb on concave cells.** `Cell2D::computeFaceKb` and its 3D counterpart
  take Kb as the largest triangle (tetrahedron) spanned by the face and a cell
  vertex. On concave (agglomerated) cells this simplex can lie outside the
  cell, so Kb is overestimated and `createPenaltyExpressionKb` gives a smaller
  penalty than intended. Use only simplices inside the cell, for example the
  sub-tessellation simplices adjacent to the face, and rerun the elasticity
  examples. `vulpes/geometry/cell.cpp`
- **Linear solves do not check convergence.** `la::LinearSolver::solve` ignores
  the `KSPConvergedReason`, so a diverged solve, or one stopped at the
  iteration limit (default 1000), goes unnoticed. `vulpes/la/linear_solver.cpp`
- **Direct solves without a solver package.** `TimeIntegratorDIRKIMEX` and the
  projections in `dg_utils.hpp` use PrecondOnly + LU without naming a package.
  PETSc's own LU is sequential, so on more than one rank they rely on PETSc
  picking an external package. `CrankNicolsonGeneralized` sets MUMPS explicitly.
- **QFree products of non-scalar expressions** (matrix times matrix, row vector
  times matrix, general case with different numbers of columns) are not
  implemented; they abort with a message, use the Simplexify integrator.
  `vulpes/fe/fe_expressions/fe_expr_op.hpp`
- **IMEX: PETSc LU workaround.** `TimeIntegratorDIRKIMEX` copies the stage
  operator before each solve because of a PETSc LU (inode) bug, whose patch is
  pasted in the comment. Find the PETSc version that needs it, report it
  upstream or drop the copy. `vulpes/timeintegration/dae/imex.hpp`
- **Eigen views of `la::Vector` never restore the PETSc array**
  (`toEigenMap`, `toLocalEigenMap`): replace them with an RAII view.
  `vulpes/la/vector.cpp`
- **Wave example on the disk.** Test 16 at p = 1 converges in L2 at about 1.5 on
  coarse meshes, while p = 2 gives 3.03. Not understood.
  `examples/assembly/wave/wave_test_cases.hpp`

## Parallel (MPI)

- **The wave example and `LeapfrogSolver` run on one rank.** The example refuses
  more ranks, because its meshes and DoF numbering are serial, and the solver is
  tested in serial only. `examples/assembly/wave/wave_2d_main.cpp`,
  `test/serial/timeintegration/test_leapfrog.cpp`

- **3D periodic meshes** are not implemented (`CellManager` throws).
  `vulpes/assemble/cell_manager.hpp`
- **Field expressions in parallel** read owned dofs only, which holds after
  `DofHandler::renumberMpiSubdomainWise()`; parallel runs must call it.
- **Output.** `MeshExporter` ignores the periodic-mesh code for a
  `ParallelMesh`, and `.pvtu/.vtu` export of a periodic `ParallelMesh` is not
  supported there; `MeshExporterSubmesh` handles parallel periodic output but
  does not write metadata (`attachMetadata`). `vulpes/geometry/mesh_exporter.hpp`
- **`projectSolution` (full mesh) is serial only**: the vertex averaging would
  need communication. In parallel use `projectSolutionSubmesh` after
  `renumberMpiSubdomainWise()`; calling the renumbering automatically for
  parallel meshes would remove that requirement.
  `vulpes/postprocessing/project_solution.hpp`
- **`CellManager::getCells()`** returns the raw buffer, including cells not
  built (null entries); `computeMeshDiameter` and `computeMinMeshDiameter`
  dereference every entry. Add an owned-cells accessor or null guards.
  `vulpes/assemble/cell_manager.hpp`,
  `examples/assembly/advection/common/runtime_utilities.hpp`
- **`ParallelMesh` broadcasts the full connectivity** to every rank instead of
  scattering it per rank (scalability). `vulpes/geometry/parallel_mesh.hpp`
- **`ParallelMesh` binary serialization** (Boost.Serialization) has no test.
- **`SparseMatrix`**: check the preallocation (`MAT_NEW_NONZERO_ALLOCATION_ERR`
  in Debug) and warn when the owned rows are too unbalanced.
  `vulpes/la/sparse_matrix.cpp`, `vulpes/la/sparse_matrix.hpp`
- **MPI Laplacian examples, known limitations**: ParMETIS agglomeration,
  distributed agglomerated mesh pipeline, MPI-reduced integral and jump errors,
  periodic meshes. `examples/assembly/laplacian/MPI/`

## Meshes and geometry

- **Voronoi mesher (VulPoly)**: truncate the distance computations, number of
  closest points to a fixed point (2 * dim or 2 + dim), k-d tree for that
  search, whether sorting those points is needed (they could be moved onto any
  circle around the fixed point), small-edge removal constraint, remove
  degenerate edges before the collapse. Also: review voro++ (suspected small
  bugs), qhull as an alternative, parallel Voronoi generation.
  `vulpes/geometry/mesher.hpp`
- **2D mesh tolerance** is fixed; make it a parameter or relative to the mesh
  size. `vulpes/geometry/mesh/mesh_2d.cpp`
- **3D reader**: no check for unique vertices; metadata is not read.
  `vulpes/geometry/mesh/mesh_3d.cpp`
- **Mesh tags and metadata**: multicomponent tags and field data are not
  supported; some mesh operations do not transfer boundary, edge or vertex
  tags; serialization and comparison ignore tags and metadata.
  `vulpes/geometry/mesh/mesh_base.hpp`, `vulpes/geometry/mesh/mesh_2d.cpp`
- **Cell index type**: cells are instantiated for `int32_t` indices only, so a
  mesh has at most 2^31 - 1 cells; other index types need a compatible
  simplexification. `vulpes/geometry/cell.cpp`
- **k-means**: the initialization (k-means++) cannot be chosen; `fit()` prints
  one line per iteration. `vulpes/geometry/kmeans.cpp`
- **Short boundary edges on polygons.** VulPoly moves vertices onto the boundary,
  which can leave very short boundary edges. `polygon_utilities::meshPolygon`
  collapses them in the examples, in two passes at 2% of the average cell size;
  the mesher could do it. Swapping the clipping and the collapse in the mesher did
  not help on Lake Como. `vulpes/geometry/mesher.hpp`,
  `examples/mesh/generation/polygon_utilities.hpp`
- **Meshes with one periodic direction.** `rectangle_periodic` stores a period of
  0 in the other direction. They are tested in serial only, not with
  `ParallelMesh`. The shallow-water `rescaleMesh` takes the periods as the domain
  size, so it would divide by zero on such a mesh; no example gives it one today.
  `vulpes/geometry/mesh/mesh_2d.cpp`,
  `examples/assembly/shallow_water/runtime_utilities.hpp`

## Finite elements

- **Simplex FE spaces**: the simplex mapping is not computed; a static variable
  in `fe_lagrange_simplex.cpp` should be reconsidered.
  `vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp`,
  `vulpes/fe/fe_spaces/fe_modal_simplex.hpp`
- **The discontinuous nodal spaces** (`FeSpaceLagrangeDP/DQ`,
  `FeSpaceSpectralDP/DQ`) are used by no test or example.
- **`la::Tensor`** supports flattened tensors only (general (N, Ni, Nj) form).
  `vulpes/la/tensor.hpp`
- **Optional 3D basis scaling on the neighbour side**: with `EnableScaling`, a
  face form with a leaf that reads neighbour values is stored per neighbour,
  and `applyBasisScaling` rescales it as if the test function (linear forms)
  or one of test and trial (bilinear forms) were the neighbour's: by 1/s_n and
  1/(s s_n). A form whose test and trial are the cell's own, e.g.
  `FeExpressionFacePointsNeedNeigh * v`, needs 1/s and 1/s^2.
  `vulpes/assemble/integrator_base.hpp`

## Performance

- **Simplexify integrator inner loops**: local copies for cache locality,
  position of `std::apply` in the loop nest.
  `vulpes/assemble/integrator_simplexify.hpp`
- **QFree**: choose P or Q integration from the polynomial type.
  `vulpes/assemble/integrator_qfree.hpp`
- **`FeValues`**: memory alignment, update only what is needed.
  `vulpes/fe/fe_values.hpp`
- **`DofPolicy` lookup**: an `unordered_map` could be faster.
  `vulpes/fe/dof_policy.hpp`
- **`DofHandler`**: the sort of the dof-to-cell rows may be redundant in serial.
  `vulpes/dofs/dof_handler.hpp`
- **Diagnostics in the SWE example** issue several separate `MPI_Allreduce`
  calls per snapshot; batch them if output becomes a bottleneck.
- **Cell cache shared by integrators**: the optional cache of the Simplexify
  integrator (`setCellCache`: tessellation and reference tables of each cell,
  used by the SWE example and by heat with `cell_cache`) lives in the
  integrator, so integrators built anew at each call (error norms,
  projections, callbacks of the time integrators) cannot reuse it. Kept in
  `CellManager`, it would serve them all, with tables keyed by sub-simplex,
  face and quadrature rule instead of call order.
  `vulpes/assemble/integrator_simplexify.hpp`
- **Automatic coefficient caching**: `fe::cached` evaluates a coefficient once
  per quadrature point instead of once per basis function; applying it by
  itself to composite coefficients would need filling on first use (the qfree
  integrator also calls `precompute`) and a guard against coefficients that
  depend on the block indices. `vulpes/fe/fe_expressions/fe_expr_unary.hpp`
- **Neighbour `FeValues` per cell**: `WeakFormIntegratorBase::preallocate`
  calls `createNeighValues()` (a heap allocation) for every cell; create it
  once when neighbours are needed. `vulpes/assemble/integrator_base.hpp`
- **IMEX mass matrix**: the mass matrix is set again as the solver operator at
  every stage, so with LU it is refactorized up to twice per stage; a second
  `LinearSolver` for `M`, set once, avoids it.
  `vulpes/timeintegration/dae/imex.hpp`
- **`SparseMatrix` insertion** calls `MatSetOption(MAT_ROW_ORIENTED)` at every
  insertion; set it only when the orientation changes.
  `vulpes/la/sparse_matrix.cpp`
- **`CellManager::getCell`**: on the first call the mapping is constructed
  twice (to normalize the cell and to store it), and the profiler is started
  and stopped in this hot path. `vulpes/assemble/cell_manager.hpp`
- **`forceEqualMean`** projects the constant shift with a global mass solve
  (LU); `la::constantModalCoefficients` gives the coefficients cell by cell
  without a solve. `vulpes/assemble/dg_utils.hpp`, `vulpes/la/gamg.hpp`

## Tests and infrastructure

- **Coverage** under ctest is about 68% of the lines. Not covered:
  agglomeration (k-means, ParMETIS, GNN), the Voronoi mesher, mesh metrics,
  GAMG, `vector_block_utils`; little coverage of `LinearSolver`.
- **Time integration: extend the tests and the use of the library
  integrators.** The IMEX MPI test checks the convergence order of 3 Butcher
  tables (one explicit, one implicit, one IMEX pair); the other 12 are only
  checked at compile time for consistency (b sums to 1, rows of A sum to c),
  which does not catch a wrong coefficient that lowers the order. Add a cheap
  check of the order conditions of every table. Only the advection examples use
  `TimeIntegratorDIRKIMEX`: the shallow-water example could use it with an
  explicit table (such as `RK4IMEX`) instead of its own RK4.
  `test/parallel/timeintegration/test_dae_imex.cpp`, `vulpes/timeintegration/`,
  `examples/assembly/shallow_water/`
  `examples/assembly/advection/`, `examples/assembly/shallow_water/`
- **MPI tests of the assembly with ghost accumulation and of the cell cache**:
  no MPI test assembles face-neighbour terms into a local ghosted view
  (`getLocalGhostedView`, `accumulateGhostsBegin/End`), or runs the
  integrator's cell cache with ghost neighbours; only the shallow-water example
  uses them in parallel. `test/parallel/test_ghost_vector.cpp`,
  `examples/assembly/shallow_water/swe_assembly.hpp`
- **Tests under `-DNative=ON`**: `-march=native` lets GCC fuse operations into
  FMA, so results change in the last bits. `test_qfree` (concave 3D cases, 4-ulp
  checks) and `test_parser` fail on such differences, and `test_frugal` gets an
  equivalent Vandermonde decomposition with different signs. CI does not run
  `Native`.


