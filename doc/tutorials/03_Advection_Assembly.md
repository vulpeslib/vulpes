# Advection Assembly (DG)

Author: Pedro Peixoto <ppeixoto@usp.br>

This note records:

1. A standard DG upwind formulation for linear advection.
2. The specific formulation currently assembled in Vulpes in [examples/assembly/advection/advection_dg_assembly.hpp](examples/assembly/advection/advection_dg_assembly.hpp).
3. A code audit focused on the variable-velocity case.

Reference for notation and DG formulation style: F. Brezzi, L. D. Marini,
and E. Suli, *Discontinuous Galerkin methods for first-order hyperbolic
problems*, Math. Models Methods Appl. Sci. 14(12), 2004.

## 1) DG Formulation of Advection

Consider the advection problem

```math
u_t + c \cdot \nabla u = 0 \quad \text{in } \Omega \times (0,T],
```

with biperiodic boundary conditions on $[0,1] \times [0,1]$ and initial condition

```math
u(0,x) = u_0(x).
```

Here $c=c(x)$ may be constant or space-dependent. For the current variable
velocity experiment in Vulpes, the velocity is written as

```math
c(x,y) = (c_x,c_y) + c_{\mathrm{var}}(x,y),
```

where $(c_x,c_y)$ is the user-selected constant background drift, and
$c_{\mathrm{var}}$ is derived from the stream function

```math
\psi(x,y)=\frac{1}{\pi}\sin^2(\pi x)\sin^2(\pi y),
```

```math
c_{\mathrm{var},x} = \frac{\partial \psi}{\partial y} = \sin^2(\pi x)\sin(2\pi y),
\qquad
c_{\mathrm{var},y} = -\frac{\partial \psi}{\partial x} = -\sin(2\pi x)\sin^2(\pi y).
```

Since

```math
\nabla \cdot c = \nabla\cdot(c_x,c_y) + \nabla\cdot c_{\mathrm{var}} = 0 + 0 = 0,
```

the non-conservative form $u_t + c\cdot\nabla u = 0$ and the conservative form
$u_t + \nabla\cdot(cu)=0$ are equivalent for this specific velocity field.

Let $\mathcal{T}_h$ be a mesh and let

```math
V_h = \{ v \in L^2(\Omega) : v|_K \in \mathbb{P}_p(K) \text{ for all } K\in\mathcal{T}_h \}.
```

On each cell $K$, multiplying by a test function $v_h \in V_h$ and integrating
by parts gives

```math
\int_K u_t v_h\,dx
- \int_K u_h\, c\cdot\nabla v_h\,dx
- \int_K u_h v_h\, \nabla\cdot c\,dx
+ \int_{\partial K} (c\cdot n_K) u_h v_h\,ds = 0.
```

For divergence-free velocity, this simplifies to

```math
\int_K u_t v_h\,dx
- \int_K u_h\, c\cdot\nabla v_h\,dx
+ \int_{\partial K} (c\cdot n_K) u_h v_h\,ds = 0.
```

In DG, the boundary flux is replaced by a numerical flux. For linear advection,
the standard upwind flux is

```math
\widehat{f}(u^-,u^+;n) = (c\cdot n) u^{\mathrm{up}},
```

where $u^{\mathrm{up}}$ is the value from the upwind side of the face.

Equivalently, defining

```math
\beta^+(x) = \tfrac12\bigl(|c(x)\cdot n| + c(x)\cdot n\bigr)=\max(c(x)\cdot n,0),
```

the cell-wise upwind form can be written as

```math
\int_K u_t v_h\,dx
= \int_K u_h\, c\cdot\nabla v_h\,dx
- \int_{\partial K} \beta_K^+ u_h^K v_h^K\,ds
+ \sum_{e\subset \partial K\cap \mathcal{F}_h} \int_e \beta_K^+ u_h^K v_h^{K'}\,ds,
```

where $K'$ is the neighbor across face $e$.

This is the form most closely matching the Vulpes implementation.

## 2) Cellwise Derivation Matching the Vulpes Assembly

Vulpes assembles by looping over cells and then over their neighbor faces,
not by looping over the global set of faces directly.

For a given cell $K$ with outward normal $n_K$, define

```math
\beta_K^+(x) = \max(c(x)\cdot n_K,0).
```

Then the semidiscrete DG system is

```math
M \frac{dU}{dt} = A U,
```

with contributions assembled cellwise from:

```math
\text{Cell}(K) = \int_K u_h\, c\cdot\nabla v_h\,dx,
```

```math
\text{FaceDiag}(K) = -\int_{\partial K} \beta_K^+ u_h^K v_h^K\,ds,
```

```math
\text{FaceNeigh}(K,e) = \int_e \beta_K^+ u_h^K v_h^{K'}\,ds.
```

So the Vulpes operator is built as

```math
A = \sum_{K\in\mathcal{T}_h} \text{Cell}(K)
  + \sum_{K\in\mathcal{T}_h} \text{FaceDiag}(K)
  + \sum_{K\in\mathcal{T}_h} \sum_{e\subset\partial K\cap\mathcal{F}_h} \text{FaceNeigh}(K,e).
```

For periodic meshes, there are no external boundary terms; every face has a
neighbor under the periodic connectivity.

## 3) Code Notations in the Advection Example

From [examples/assembly/advection/advection_dg_assembly.hpp](examples/assembly/advection/advection_dg_assembly.hpp),
the current code defines:

- Mass term:
```math
\int_K u v\,dx
```
named in code as `wf_mass`.

- Volume advection term:
```math
\int_K u\, c\cdot\nabla v\,dx
```
named `wf_advec_cell`.

- Same-cell face upwind term:
```math
-\int_{\partial K} \beta_K^+ u v\,ds
```
named `wf_advec_face_diag`.

- Neighbor coupling upwind term:
```math
\int_e \beta_K^+ u v_{\mathrm{neigh}}\,ds
```
named `wf_advec_face_neigh`.

The assembled semidiscrete system is therefore

```math
M \dot{U} = A U + F(t),
```

with $F(t)=0$ in this pure advection example.

The velocity field is defined in [examples/assembly/advection/advection_physics.hpp](examples/assembly/advection/advection_physics.hpp):

- Constant case:
```math
c(x,y) = (c_x, c_y).
```

### Variable mode (current)

Variable mode uses a constant background drift plus a divergence-free rotational
component from streamfunction

```math
\psi(x,y) = \frac{1}{\pi}\sin^2(\pi x)\sin^2(\pi y).
```

The rotational component is

```math
c_{\mathrm{var},x} = \frac{\partial \psi}{\partial y} = \sin^2(\pi x)\sin(2\pi y),
\qquad
c_{\mathrm{var},y} = -\frac{\partial \psi}{\partial x} = -\sin(2\pi x)\sin^2(\pi y).
```

Total velocity in variable mode:

```math
c(x,y) = (c_x, c_y) + c_{\mathrm{var}}(x,y),
```

where $(c_x,c_y)$ are the user parameters from JSON.

The CFL estimate uses a safe bound

```math
|c| \le \sqrt{c_x^2+c_y^2} + 1.
```

## 4) Initial Condition and Snapshots

- In variable mode, the pulse is intentionally off-centered to avoid a
  steady-profile setup and to show visible advection/rotation.
- Snapshot collection always includes the initial and final times
  (coverage of the full time range $[0,T]$), with interior snapshots taken at
  uniform integer-step intervals.

## 5) Run

From the build directory:

```bash
./advection_main ../examples/assembly/advection/advection_parameters.json
```

Output is written under `output_vtk/` and includes solution snapshots, mesh
export, and velocity export.

<p align="center">
  <img src="figs/advection_deform.png" alt="advection plot" width="400">
</p>

<p align="center">
  Figure: Snapshot of the variable velocity case with P3 and Voronoi meshes using cx=0.5, cy=0.1, CFL=0.3 at time 1.8.
</p>