# Heat Equation on Polytopal DG Meshes

Author: Francesco Daniele, Matteo Caldana, Nicola De March, Pedro Peixoto

---

## 1. Governing Equations

We solve the heat (diffusion) equation on the unit domain $[0,1]^d$, $d \in \{2,3\}$:

$$\partial_t u - \Delta u = f, \qquad (x,t) \in \Omega \times (0, T],$$

with Dirichlet boundary condition $u = u_{\text{exact}}$ on $\partial\Omega$ and
initial condition $u(\cdot, 0) = u_{\text{exact}}(\cdot, 0)$.

---

## 2. DG Weak Form (SIPG)

Symmetric Interior Penalty Galerkin (SIPG) discretization.
On each cell $K$ with test function $v$:

**Volume:**

$$a(u,v) = \int_K \nabla u \cdot \nabla v \, dK$$

**Interior faces** (normal $n$ outward from $K$, neighbor cell $K^+$):

$$- \int_{\partial K \cap \partial K^+} \bigl[\tfrac{1}{2}(n \cdot \nabla u)\,v + \tfrac{1}{2}(n \cdot \nabla u^+)\,v - \gamma\,u\,v + \gamma\,u^+\,v\bigr] \, dA$$

**Dirichlet boundary faces:**

$$- \int_{\partial K \cap \partial\Omega} \bigl[(n \cdot \nabla u)\,v - \gamma\,u\,v\bigr] \, dA
  + \int_{\partial K \cap \partial\Omega} u_{\text{exact}}\,(\gamma\,v - n \cdot \nabla v) \, dA$$

Penalty coefficient: $\gamma = \gamma_0 \cdot p^2 / h_K$ with $\gamma_0 = 10$.

**Time integration:** Crank-Nicolson (theta-method, theta = 0.5).

---

## 3. Manufactured Solutions

### 2D, non-periodic

$$u(x,y,t) = (\cos(\pi x)\cos(\pi y) + 2)\,e^{-t}, \qquad
  f = (-1 + 2\pi^2)\cos(\pi x)\cos(\pi y)\,e^{-t} - 2\,e^{-t}$$

### 2D, doubly-periodic (biperiodic Voronoi meshes)

$$u(x,y,t) = \sin(2\pi x)\sin(2\pi y)\,e^{-t}, \qquad
  f = (8\pi^2 - 1)\sin(2\pi x)\sin(2\pi y)\,e^{-t}$$

### 3D, non-periodic

$$u(x,y,z,t) = \cos(\pi x)\cos(\pi y)\cos(\pi z)\,e^{-t}, \qquad
  f = (-1 + 3\pi^2)\cos(\pi x)\cos(\pi y)\cos(\pi z)\,e^{-t}$$

Expected L2 convergence rate: $O(h^{p+1})$.

---

## 4. Files

| File | Purpose |
|------|---------|
| `heat_physics.hpp` | Manufactured exact solutions and forcing terms (dim-generic template) |
| `heat_assembly.hpp` | SIPG assembly class, dim-generic template; no VTK coupling |
| `heat_common.hpp` | `HeatConfig` struct, JSON+CLI parser, usage printers |
| `heat_2d_main.cpp` | 2D convergence driver |
| `heat_3d_main.cpp` | 3D convergence driver |
| `heat_2d_parameters.json` | Example parameters for a 2D run |
| `heat_3d_parameters.json` | Example parameters for a 3D run |

---

## 5. Running

A complete JSON file or every positional CLI parameter must be supplied. The
programs do not search for a parameter file automatically.

### 2D

```bash
# Shipped example JSON (path supplied explicitly)
./heat_2d_main ../examples/assembly/heat/heat_2d_parameters.json

# Custom JSON
./heat_2d_main path/to/params.json

# CLI parameters without JSON
# order n_lvls mesh_kind output_path time_step final_time export_vtk
./heat_2d_main 3 4 tria output/heat 1e-4 1e-2 true

# JSON + positional overrides
./heat_2d_main path/to/params.json 3 4 tria

# Help and mesh-kind list
./heat_2d_main --help
```

### 3D

```bash
./heat_3d_main ../examples/assembly/heat/heat_3d_parameters.json
./heat_3d_main 2 3 tet output/heat 1e-3 1e-2 true
./heat_3d_main path/to/params.json 2 3 tet
./heat_3d_main --help
```

---

## 6. Parameters (JSON)

| Key | Type | Example value (2D / 3D) | Description |
|-----|------|-------------------|-------------|
| `order` | int | 2 | Polynomial order $p$ |
| `n_lvls` | int | 3 | Refinement levels for convergence study |
| `mesh_kind` | string | `tria` / `tet` | Mesh type (see --help) |
| `output_path` | string | `output/heat` | Directory for CSV and VTK output |
| `time_step` | double | `1e-4` / `1e-3` | Crank-Nicolson time step |
| `final_time` | double | `1e-2` | Simulation end time |
| `export_vtk` | bool | `true` | Export VTK snapshots at $t=0$ and $t=T$ |
| `cell_cache` | bool | `false` | Keep each cell's simplexification and reference tables of the force integrator across time steps: faster steps, more memory (JSON only) |

Positional CLI arguments override JSON values in order: `order`, `n_lvls`,
`mesh_kind`, `output_path`, `time_step`, `final_time`, `export_vtk`.
Without JSON, all seven values are required.

---

## 7. Output

- `output/heat/convergence_{dim}d_p{order}_{mesh_kind}.csv` -- h, errors, convergence orders
- `output/heat/heat_2d_p{order}_{mesh_kind}_{index}*.vtu` -- solution snapshots (2D)
- `output/heat/heat_3d_p{order}_{mesh_kind}_{index}.vtu` -- solution snapshot at final time (3D)
