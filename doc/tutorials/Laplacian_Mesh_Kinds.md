# Mesh Kinds for `01_assemble_lapl_dg_2d`

This note documents the `mesh_kind` values accepted by the example
`examples/assembly/laplacian/01_assemble_lapl_dg_2d.cpp`.

The executable expects:

```text
./01_assemble_lapl_dg_2d <order> <nlvls> <mesh_kind>
```

where `mesh_kind` selects the family of meshes used in the Laplacian DG test.

## Quick Summary

| `mesh_kind` | Mesh family | Boundary type | Source |
| --- | --- | --- | --- |
| `tria` | Structured triangular meshes | Dirichlet | Generated in code |
| `sqr` | Structured square meshes | Dirichlet | Generated in code |
| `poly_meshes` | Pre-saved polygonal meshes | Dirichlet | Read from `test/data/mesh/Mesh_P_*.vtk` |
| `kway_kmeans` | Agglomerated polygonal meshes via k-means | Dirichlet | Built from a fine triangular background mesh |
| `kway_metis` | Agglomerated polygonal meshes via ParMETIS | Dirichlet | Built from a fine triangular background mesh |
| `bisect_metis` | Hierarchical agglomerated meshes via ParMETIS bisection | Dirichlet | Built from a fine triangular background mesh |
| `bisect_kmeans` | Hierarchical agglomerated meshes via k-means bisection | Dirichlet | Built from a fine triangular background mesh |
| `bisect_gnn` | Hierarchical agglomerated meshes via a GNN model | Dirichlet | Built from a fine triangular background mesh |
| `rect_tri_periodic` | Periodic structured triangular meshes | Periodic | Generated in code |
| `rect_sq_periodic` | Periodic structured square meshes | Periodic | Generated in code |
| `voronoi_periodic` | Periodic Voronoi-like polygonal meshes | Periodic | Read from `test/data/mesh/mesh_periodic_p*.vtu` |

## General Notes

- `order` is the DG polynomial degree.
- `nlvls` controls how many meshes are generated or loaded.
- For most non-periodic families, the example builds a sequence of meshes and
  reports the error on each one.
- The periodic families are used to test the same Laplacian discretization when
  the domain is periodic and the solution is determined up to a constant.

## 1. `tria`

Structured Cartesian meshes on `[0,1] x [0,1]`, split into triangles.

- Boundary conditions: Dirichlet.
- Construction: generated in code with `geometry::mesh2d::rectangle(..., true)`.
- Refinement behavior: starts from a coarse structured mesh and creates
  `nlvls` refinement levels.
- Good for: baseline convergence checks on simple simplicial meshes.

<p align="center">
  <img src="figs/tria3.png" alt="Structured triangular mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = tria</code>, Dirichlet boundary conditions.
</p>

---

## 2. `sqr`

Structured Cartesian meshes on `[0,1] x [0,1]`, using square cells.

- Boundary conditions: Dirichlet.
- Construction: generated in code with `geometry::mesh2d::rectangle(..., false)`.
- Refinement behavior: same refinement sequence idea as `tria`, but with
  quadrilateral cells.
- Good for: comparing DG behavior between triangular and tensor-product cells, and also comparing with usual Finite Difference and Finite Volume methods.

<p align="center">
  <img src="figs/sqr3.png" alt="Structured triangular mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = sqr</code>, Dirichlet boundary conditions.
</p>

---

## 3. `poly_meshes`

Pre-saved polygonal meshes loaded from disk.

- Boundary conditions: Dirichlet.
- Construction: read from `test/data/mesh/Mesh_P_*.vtk`.
- File pattern: `Mesh_P_8.vtk`, `Mesh_P_16.vtk`, `Mesh_P_32.vtk`, and so on,
  depending on the requested level.
- Good for: testing the polygonal formulation on static benchmark meshes.

<p align="center">
  <img src="figs/poly_meshes3.png" alt="Polygonal mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = poly_meshes</code>, Dirichlet boundary conditions.
</p>

---

## 4. `kway_kmeans`

Agglomerated polygonal meshes produced by direct k-way partitioning with
k-means.

- Boundary conditions: Dirichlet.
- Construction: starts from a fine `1024 x 1024` triangular background mesh and
  agglomerates cells with `geometry::MethodType::DirectKWay`.
- Interpretation: each level corresponds to a different target number of
  agglomerated regions.
- Good for: studying non-hierarchical agglomeration driven by clustering.


<p align="center">
  <img src="figs/kway_kmeans2.png" alt="Agglomerated mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = kway_kmeans</code>, Dirichlet boundary conditions.
</p>

---

## 5. `kway_metis`

Agglomerated polygonal meshes produced by direct k-way partitioning with
ParMETIS.

- Boundary conditions: Dirichlet.
- Construction: also starts from a fine `1024 x 1024` triangular background
  mesh.
- Interpretation: similar to `kway_kmeans`, but the agglomeration is graph-based
  rather than cluster-based.
- Good for: comparing ParMETIS partitioning against k-means agglomeration.

<p align="center">
  <img src="figs/kway_metis2.png" alt="Agglomerated mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = kway_metis</code>, Dirichlet boundary conditions.
</p>

---

## 6. `bisect_metis`

Hierarchical agglomerated meshes generated by repeated ParMETIS bisection.

- Boundary conditions: Dirichlet.
- Construction: starts from the same fine triangular background mesh and applies
  `geometry::MethodType::BisectNRef`.
- Interpretation: this produces a refinement sequence based on repeated binary
  splits, rather than independent k-way partitions.
- Good for: multilevel studies and hierarchical agglomeration experiments.

<p align="center">
  <img src="figs/bisect_metis2.png" alt="Agglomerated mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = bisect_metis</code>, Dirichlet boundary conditions.
</p>

---

## 7. `bisect_kmeans`

Hierarchical agglomerated meshes generated by repeated k-means bisection.

- Boundary conditions: Dirichlet.
- Construction: same background mesh as the other agglomerated cases.
- Interpretation: similar to `bisect_metis`, but the split is determined by the
  k-means agglomeration machinery.
- Good for: comparing hierarchical k-means and hierarchical ParMETIS outputs.

<p align="center">
  <img src="figs/bisect_kmeans3.png" alt="Agglomerated mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = bisect_kmeans</code>, Dirichlet boundary conditions.
</p>

---

## 8. `bisect_gnn`

Hierarchical agglomerated meshes generated by a graph neural network model.

- Boundary conditions: Dirichlet.
- Construction: starts from the same fine triangular background mesh and uses
  the models in `vulpes/geometry/gnn_models/`.
- Interpretation: the agglomeration choices are learned rather than defined only
  by geometric or graph partitioning rules.
- Good for: comparison with other agglomeration methods.

<p align="center">
  <img src="figs/bisect_gnn3.png" alt="Agglomerated mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = bisect_gnn</code>, Dirichlet boundary conditions.
</p>

---

## 9. `rect_tri_periodic`

Periodic structured meshes on `[0,1] x [0,1]`, split into triangles.

- Boundary conditions: periodic.
- Construction: generated in code with
  `geometry::mesh2d::rectangle_periodic(..., true)`.
- Special case: if `nlvls <= 0`, the example builds a single lightweight `3 x 3`
  periodic mesh for debugging.
- Otherwise: the sequence uses `n = 2^(2+i)` for `i = 0, ..., nlvls`.
- Good for: periodic manufactured-solution tests on a simple structured mesh.


<p align="center">
  <img src="figs/rect_tri_periodic3.png" alt="Rectangular periodic triangular mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = rect_tri_periodic</code>, periodic boundary conditions.
</p>

---

## 10. `rect_sq_periodic`

Periodic structured meshes on `[0,1] x [0,1]`, using square cells.

- Boundary conditions: periodic.
- Construction: generated in code with
  `geometry::mesh2d::rectangle_periodic(..., false)`.
- Special case: if `nlvls <= 0`, the example builds a single lightweight `3 x 3`
  periodic mesh for debugging.
- Otherwise: the sequence uses `n = 2^(2+i)` for `i = 0, ..., nlvls`.
- Good for: periodic tests on tensor-product cells.


<p align="center">
  <img src="figs/rect_sq_periodic3.png" alt="Rectangular periodic squared mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = rect_sq_periodic</code>, periodic boundary conditions.
</p>

---

## 11. `voronoi_periodic`

Periodic polygonal meshes read from pre-saved Voronoi-style files.

- Boundary conditions: periodic.
- Construction: read from `test/data/mesh/mesh_periodic_p*.vtu`.
- File sequence: `mesh_periodic_p0_voronoi.vtu`, `mesh_periodic_p1_voronoi.vtu`,
  and so on.
- Level cap: the code limits `nlvls` to `8` to avoid requesting files that do
  not exist.
- Special case: if `nlvls <= 0`, the example falls back to
  `examples/data/mesh_periodic_almost_squared.vtu` for debugging.
- Good for: periodic DG tests on polygonal/Voronoi-like cells.

<p align="center">
  <img src="figs/voronoi_periodic3.png" alt="Periodic Voronoi mesh" width="200">
</p>

<p align="center">
  Figure: <code>mesh_kind = voronoi_periodic</code>, periodic boundary conditions.
</p>


---

## Suggested Figure Convention

If you want a consistent layout, one simple pattern is:

```text
Figure: mesh family at a representative refinement level.
Caption: mesh_kind = <name>, boundary type, and how it was generated.
```

For example, each figure caption can record:

- the exact `mesh_kind`
- whether the mesh is Dirichlet or periodic
- whether it is generated, loaded from file, or agglomerated
- the refinement level or representative size used in the image