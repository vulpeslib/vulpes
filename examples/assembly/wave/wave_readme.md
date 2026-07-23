 # Wave Equation (2D, DG + Leapfrog)

 Author: Francesco Daniele, Matteo Caldana, Nicola De March, Pedro Peixoto

 Numerical Analysis for Partial Differential Equations Project: "Waves and their Boundaries"

 Students: Francesco Barrale, Andrea Cassarà, Samuele Vincenzo Angelone.
 
 Tutors: Pedro Peixoto, Paola Francesca Antonietti

 ---

 ## 1. Governing Equation

 This README describes the 2D wave case on the unit domain $[0,1]^2$.

 We solve the wave equation with propagation speed $c$:

 $$\partial_{tt} u - c^2\,\Delta u = f(x,t), \qquad (x,t) \in \Omega \times (0,T],$$

 with initial conditions:

 $$u(x,0) = u_{\text{exact}}(x,0), \qquad \partial_t u(x,0) = v_{\text{exact}}(x,0),$$

 and with biperiodic boundary conditions (periodicity in both $x$ and $y$) when requested by the `mesh_kind = "periodic"` parameter.

 **Note:** the repository provides only the 2D case for this example; the 3D case is not supported here.

 ---

 ## 2. DG Weak Form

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

 **Time integration:** time integration is performed with the Leapfrog method, suitable for the wave equation (an explicit second-order time-stepping scheme). The time solver used is `timeintegration::LeapfrogSolver`.

 ---

 ## 3. Manufactured Solutions

 The manufactured solutions (exact solution and forcing `f`) used in tests are defined in `wave_physics.hpp` (see `examples/assembly/wave`). In every test case the wave propagation speed c = 1. The file exposes several periodic 2D test cases selectable via the `test_case` parameter (1..5). The exact solutions `u_{exact}(x,y,t)` implemented in `WavePhysics::exactSolution` for the periodic 2D tests are:

 - Test case 1 (periodic):

 $$u_{exact}(x,y,t) = \cos\bigl(2\pi\,(x + y - \sqrt{2}\,t)\bigr)$$

 - Test case 2 (periodic):

 $$u_{exact}(x,y,t) = \cos(2\pi x)\,\cos(2\pi y)\,\cos(2\pi t)$$

 - Test case 3 (periodic):

 $$u_{exact}(x,y,t) = \sin\bigl(2\pi\,(x + y - 2\,t)\bigr)$$

 - Test case 4 (periodic):

 $$u_{exact}(x,y,t) = \bigl(\sin(2\pi x) + \cos(4\pi y)\bigr)\,(1 + t^2)$$

 - Test case 5 (periodic):

 $$u_{exact}(x,y,t) = \cos(2\pi x)\,\sin(4\pi y)\,\cos(2\pi t) + \sin(4\pi x)\,\cos(2\pi y)\,\sin(2\pi t)$$

 Use these expressions when `mesh_kind = "periodic"` (biperiodic meshes). The corresponding exact temporal derivative / velocity fields are provided by `WavePhysics::exactVelocity`, and forcing functions `f` are available via `WavePhysics::force`.

 For non-periodic or other configurations the physics module currently exits (not implemented) — consult `wave_physics.hpp` for implementation details and available test cases.

 ---

 ## 4. Files (folder `examples/assembly/wave`)

 | File | Purpose |
 |------|---------|
 | `wave_physics.hpp` | Manufactured solutions and forcing terms for the wave problem |
 | `wave_assembly.hpp` | DG assembly class for the wave (builds mass, DG stiffness, projection helpers) |
 | `wave_common.hpp` | `WaveConfig` struct, JSON+CLI parser, help/usage |
 | `wave_2d_main.cpp` | 2D driver for convergence studies and output |
 | `wave_2d_parameters.json` | Default parameters for the 2D example |
 | `wave_readme.md` | This file (example-specific documentation for the wave case) |

 ---

 ## 5. Running

 ### 2D (default)

 ```bash
 # Run with default parameters from wave_2d_parameters.json
 ./wave_2d_main

 # Run with a custom JSON
 ./wave_2d_main path/to/wave_2d_parameters.json

 # JSON + positional overrides: order  n_lvls  mesh_kind
 ./wave_2d_main wave_2d_parameters.json 3 4 tria

 # Help and mesh-kind list
 ./wave_2d_main --help
 ```

 **Supported mesh kinds:** `tria`, `quad`, `poly`, `periodic` (the `periodic` option enables biperiodic meshes).

 ---

 ## 6. Parameters (JSON)

 The file `wave_2d_parameters.json` contains the main parameters used by the driver. Relevant keys are:

 | Key | Type | Default (example) | Description |
 |-----|------|-------------------|-------------|
 | `order` | int | 3 | Polynomial order $p$ of the DG basis |
 | `n_lvls` | int | 3 | Number of refinement levels for the convergence study |
 | `mesh_kind` | string | `periodic` | Mesh type: `tria`, `quad`, `poly`, `periodic` |
 | `output_path` | string | `output/wave` | Directory for CSV and VTK output |
 | `time_step` | double | `1e-5` | Time step used by the leapfrog solver |
 | `final_time` | double | `1e-3` | Final simulation time |
 | `c_propagation_speed` | double | `1.0` | Propagation speed $c$ in the wave equation |
 | `export_vtk` | bool | `false` | If true, export VTK snapshots at t=0 and t=final_time |
 | `export_intermediate_steps` | bool | `false` | If true, save intermediate snapshots at configured intervals |

 Positional CLI arguments override the JSON in order: `order`, `n_lvls`, `mesh_kind`.

 ---

 ## 7. Output

 - `output/wave/convergence_2d_p{order}_{mesh_kind}.csv` -- convergence table (h, L2 errors, energy errors, convergence orders)
 - `output/wave/wave_2d_p{order}_{mesh_kind}_{index}_dt{dt}_step{step}.vtu` -- VTK snapshot files (naming follows `exportSolutionVTK` in the driver)
 - any log/Profiler output printed to stdout

 ---


