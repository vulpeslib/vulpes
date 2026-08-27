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

 ## 8. Benchmark

 The file `benchmark_wave.py` contains a python script that can be used to start runs with different combinations of parameters. In detail, it uses inputs from `benchmark_wave_parameters.json` to build .json files which will be used to start the solver on a specified case with given parameters. Multiruns are built using a cartesian product of the parameters, and therefore the solver is run with all possible combinations of them. Here is the list of keys in the `benchmark_wave_parameters.json` file:


 | Key | Type  | Description |
 |-----|-------|-------------|
 | `meshes` | list of str | List of meshes. Will probably be removed in later versions |
 | `orders` | list of int | List of orders used for the runs |
 | `time_steps` | list of double | List of time steps |
 | ` n_lvls ` | list of int | List of refinement levels. Notice that each run is execute with the `only_final` option, so this selects the only refinement for a specific run |
 | `test_numbers` | list of int | List of test cases from `wave_test_cases.hpp`. Notice that some test cases require a specific mesh, and therefore should not be mixed with the others
 | `cfl_numbers` | list of double | List of CFL numbers |
 | `output_path` | str | Directory for the output files.
 | `base_json` | str | Directory for the base json file that will be overwritten with new parameters. All values unspecified by the multirun will remain the same as the one in this .json file
 | `exe_path` | str | Path to the compiled `wave_2d_main` executable
 | `hide_output` | bool | If false, the python script will print on terminal the `stdout` produced by the solver. True by default
 | `max_parallel_jobs` | int | Number of parallel call to the solver. Each job will handle one run

 All paths are relative to the position of the `benchmark_wave.py` file. To run the python script simply use this command while in the `wave` dir 
 ```bash
python3 benchmark_wave.py
 ```   

### Output
Each multirun will create a folder in the selected `output_path` whose name is a timestamp generated when the multirun is started. Inside that folder is possible to find:
- A `_config` folder containing the generated .json files
- A `results.csv` containing all relevant info about a completed run
- A `postrprocessing` folder containing .png files with plots from convergence analysis, if at least one was done    

### Example of use
```json
    "meshes": ["periodic"],
    "orders": [1, 2, 3],
    "time_steps": [],
    "n_lvls": [1, 2, 3], 
    "test_numbers": [3, 4],
    "cfl_numbers": [0.1, 0.05, 0.025],
```
Starting a run with these parameters in `benchmark_wave_parameters.json` will launch a total of $3 \cdot 3 \cdot 2 \cdot 3 = 54$ runs whose parameters are a combination of all the listed ones. One major detail is that `cfl_numbers` and `time_step` can't be combined: that means a multirun containing both lists will create two sets of combinations, one using `use_cfl` as true and another with this parameter set to false. In our example, an empty list for `time_steps` means that no run will be started by manually setting the time step. If instead we suppose to insert three values in the time step list we would get double (not three times as many!) runs, to a total of 108


 ---





