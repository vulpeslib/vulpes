# Advection Assembly (DG)

Author: Pedro Peixoto <ppeixoto@usp.br>

This note records:

1. A standard DG upwind formulation for linear advection.
2. The specific formulation currently assembled in Vulpes in [examples/assembly/advection/advection_dg_assembly.hpp](examples/assembly/advection/advection_dg_assembly.hpp).
3. A code audit focused on the variable-velocity case.

Reference for notation and DG formulation style: F. Brezzi, L. D. Marini,
and E. Suli, *Discontinuous Galerkin methods for first-order hyperbolic
problems*, Math. Models Methods Appl. Sci. 14(12), 2004.

## 1) Theoretical DG Formulation of Linear Advection

Consider the advection problem

```math
u_t + c \cdot \nabla u = 0 \quad \text{in } \Omega \times (0,T],
```

with biperiodic boundary conditions on $[0,1] \times [0,1]$ and initial condition

```math
u(0,x) = u_0(x).
```

Here $c=c(x)$ may be constant or space-dependent. For the current variable
velocity experiment in Vulpes, $c$ is derived from a stream function and is
therefore divergence-free:

```math
\psi(x,y)=-\sin(\pi x)\cos(\pi y),
```

```math
c_x = \frac{\partial \psi}{\partial y} = \pi \sin(\pi x)\sin(\pi y),
\qquad
c_y = -\frac{\partial \psi}{\partial x} = \pi \cos(\pi x)\cos(\pi y).
```

Since

```math
\nabla \cdot c = \frac{\partial c_x}{\partial x} + \frac{\partial c_y}{\partial y}=0,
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

with $F(t)=0$ in the pure advection example.

The velocity field is defined in [examples/assembly/advection/advection_physics.hpp](examples/assembly/advection/advection_physics.hpp):

- Constant case:
```math
c(x) = (c_x,c_y).
```

- Variable case from stream function:
```math
c(x,y) = \bigl(\pi\sin(\pi x)\sin(\pi y),\,\pi\cos(\pi x)\cos(\pi y)\bigr).
```

The upwind coefficient is created in [vulpes/assemble/dg_utils.hpp](vulpes/assemble/dg_utils.hpp)
through `createUpwindFlux<dim>(velocity_func)` for both constant and
spatially-varying velocity fields.

## 4) Audit of the Current Variable-Velocity Implementation

This section is the key check for the current code.

### 4.1) What is already compatible with variable velocity

The volume term uses

```cpp
auto velocity = m_physics.velocityExpression();
auto wf_advec_cell = u * fe::inner(velocity, fe::grad(v));
```

So inside cells, the velocity is treated as a finite-element expression and is
evaluated through the quadrature machinery. This is the correct direction for
space-dependent advection velocity.

Also, for the current stream-function field, $\nabla\cdot c = 0$, so the code
is consistent with the divergence-free weak form that omits the volume term

```math
-\int_K u v\, \nabla\cdot c\,dx.
```

### 4.2) What is not fully compatible yet

There are still important issues for the variable-velocity case.

#### Issue 1: historical note (resolved)

The previous variable-upwind path sampled $c\cdot n$ once per face centroid.
The current implementation of

```cpp
createUpwindFlux<dim>(velocity_func)
```

uses a q-point based expression and evaluates velocity at face quadrature
points in physical space, so it is consistent with other variable-velocity FE
expressions.

The historical centroid-only approximation was

```math
\beta_K^+(x) \approx \beta_K^+(x_{e,\mathrm{center}})
```

as a face-constant approximation.

This is exact for constant velocity, but for variable velocity it is only an
approximation. A fully consistent DG implementation should evaluate

```math
\beta_K^+(x)=\max(c(x)\cdot n_K,0)
```

at each face quadrature point, not only at the centroid.

This is a likely source of wrong or overly diffusive/unstable behavior when
the velocity varies strongly along the face.


## 6) How to run the advection example

After building the project, the advection example can be run from the build
directory as:

```bash
./advection_main ../examples/assembly/advection/advection_parameters.json
```

Output is written under `output_vtk/`, including:

- numerical snapshots,
- mesh export,
- velocity export (`cx`, `cy`),
- exact/error exports in the constant-velocity case.

For the variable-velocity case, velocity visualization is useful for checking
the stream-function field, but `u_exact` and `error` should not yet be used as
validation diagnostics.