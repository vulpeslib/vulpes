# Laplacian Assembly (DG)

This note records:

1. A standard DG (interior penalty) formulation for the Laplacian.
2. The specific formulation assembled in Vulpes in [examples/assembly/laplacian/01_assemble_lapl_dg_2d.cpp](examples/assembly/laplacian/01_assemble_lapl_dg_2d.cpp).

Reference for notation and DG formulation style: L. Cangiani, Z. Dong,
E. H. Georgoulis, and P. Houston, *hp-Version Discontinuous Galerkin Methods
on Polygonal and Polyhedral Meshes*, Springer, 2017. DOI: [10.1007/978-3-319-19800-2](https://doi.org/10.1007/978-3-319-19800-2)

## 1) Theoretical DG Formulation of the Laplacian

Consider the Poisson problem

```math
-\Delta u = f \quad \text{in } \Omega,
```
with Dirichlet boundary condition

```math
u = g \quad \text{on } \partial\Omega.
```

Let $\mathcal{T}_h$ be a mesh, $\mathcal{F}_h$ the set of interior faces, and $\mathcal{F}_h^{\mathcal{B}}$ the set of boundary faces. For a scalar $w$ and vector $\tau$, on an interior face shared by elements $K^+$ and $K^-$ (with outward normals $n^+,n^-$), define

```math
\{\!\{w\}\!\} = \tfrac12(w^+ + w^-), \qquad
\{\!\{\tau\}\!\} = \tfrac12(\tau^+ + \tau^-), \qquad
[\![w]\!] = w^+ n^+ + w^- n^-.
```



A standard symmetric interior penalty DG (SIPG) bilinear form is

```math
a_h(u_h,v_h)
= \sum_{K\in\mathcal{T}_h} \int_K \nabla u_h\cdot\nabla v_h\,dx
- \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e \{\!\{\nabla u_h\}\!\}\cdot [\![v_h]\!] \,ds
- \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e \{\!\{\nabla v_h\}\!\}\cdot [\![u_h]\!] \,ds
+ \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e \gamma [\![u_h]\!]\cdot[\![v_h]\!] \,ds.
```

The linear functional for Dirichlet data is typically

```math
\ell_h(v_h)
= \sum_{K\in\mathcal{T}_h}\int_K f v_h\,dx
- \sum_{e\in\mathcal{F}_h^{\mathcal{B}}} \int_e g\,\nabla v_h\cdot n\,ds
+ \sum_{e\in\mathcal{F}_h^{\mathcal{B}}} \int_e \gamma g v_h\,ds.
```
where $\gamma$ is the discontinuous penalty function.


The DG problem is: find $u_h\in V_h$ such that

```math
a_h(u_h,v_h) = \ell_h(v_h) \qquad \forall v_h\in V_h.
```

## 2) Cellwise derivation

Vulpes, and in fact most DG codes, loop over cells and then the edges of the respective cells, not through the whole set of faces directly. Here we will re-write the formulation above to accommodate for that.

We will look into the internal edge term, dropping the $_h$ for brevity, and noting that $n^+=-n^-$. 
```math
  - \{\!\{\nabla u\}\!\}\cdot [\![v]\!] - \{\!\{\nabla v\}\!\}\cdot [\![u]\!] =\\
  - \frac{1}{2}(\nabla u^{+} +\nabla u^{-}) \cdot (v^+ n^+ + v^- n^-) -  \frac{1}{2}(\nabla v^+ + \nabla v^-)\cdot (u^+n^++u^-n^-) =\\
  - \frac{1}{2}(\nabla u^{+}\cdot n^+)v^+ - \frac{1}{2}(\nabla u^{-}\cdot n^-)v^- 
   + \frac{1}{2}(\nabla u^{+}\cdot n^+)v^- + \frac{1}{2}(\nabla u^{-}\cdot n^-)v^+  + \\ 
   - \frac{1}{2}(\nabla v^{+}\cdot n^+)u^+ - \frac{1}{2}(\nabla v^{-}\cdot n^-)u^- 
   + \frac{1}{2}(\nabla v^{+}\cdot n^+)u^- + \frac{1}{2}(\nabla v^{-}\cdot n^-)u^+ .
```
We will split these terms into the cell interior forms (C), that do not have mixed terms with cell and neighbor, and the mixed ones, with connections to neighbors (N), so that 
```math
- \{\!\{\nabla u\}\!\}\cdot [\![v]\!] - \{\!\{\nabla v\}\!\}\cdot [\![u]\!] = C+N
```
with
```math
C = C^++C^- = \\- \frac{1}{2}(\nabla u^{+}\cdot n^+)v^+ - \frac{1}{2}(\nabla u^{-}\cdot n^-)v^- \\
- \frac{1}{2}(\nabla v^{+}\cdot n^+)u^+ - \frac{1}{2}(\nabla v^{-}\cdot n^-)u^-  
```

```math
N = N^+ + N^- = \\ 
\frac{1}{2}(\nabla u^{+}\cdot n^+)v^- + \frac{1}{2}(\nabla u^{-}\cdot n^-)v^+   \\ 
   + \frac{1}{2}(\nabla v^{+}\cdot n^+)u^- + \frac{1}{2}(\nabla v^{-}\cdot n^-)u^+,
```
where
```math
C^+ = - \frac{1}{2}(\nabla u^{+}\cdot n^+)v^+ - \frac{1}{2}(\nabla v^{+}\cdot n^+)u^+ 
```
```math
N^+ = \frac{1}{2}(\nabla u^{+}\cdot n^+)v^-+ \frac{1}{2}(\nabla v^{+}\cdot n^+)u^-
```
and similar for $C^-$ and $N^-$, just swapping $+$ for $-$, and vice versa. Note C only depends on the respective cell (either $K^+$ or $K^-$, but not both). Therefore our original form reads as:
```math
- \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e \{\!\{\nabla u_h\}\!\}\cdot [\![v_h]\!] \,ds
- \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e \{\!\{\nabla v_h\}\!\}\cdot [\![u_h]\!] \,ds = \\
=  \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e C_e^+ + C_e^- + N_e^+ + N_e^- \, ds
```

There are 2 important things happening here:
- For each edge $e$ in the mesh, both cells $K^+$ and $K^-$ have added contributions, so when we move to cellwise computation, we need only to accommodate for the respective cell contributions, that is,
```math
 \sum_{K\in\mathcal{T}_h} \sum_{e\in K } \int_e C_e^K \, ds 
= \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e C_e^+ + C_e^- \, ds
```
and the same for the $N$.

- For each term $C$ or $N$ we have the sum of the form and their respective "transpose" form (swapping trial and test functions), for instance, $\frac{1}{2}(\nabla u^{+}\cdot n^+)v^+$ and $\frac{1}{2}(\nabla v^{+}\cdot n^+)u^+$.

Now, defining 
```math
\text{IA}^K = - \sum_{e\in K } \int_e \frac{1}{2}(\nabla u^{K}\cdot n^K)v^K \, ds
```
and 
```math
\text{IAn}^K_e = \int_e \frac{1}{2}(\nabla u^{K}\cdot n^K)v^{K'} \, ds,
```
where $K'$ is the neighbour cell of $K$ with respect to the given edge/face $e$, and we highlight that
```math
\text{IA}^K + (\text{IA}^K)^t = \sum_{e\in K } \int_e C_e^K,
```
where $()^t$ here means the transposition of trial and test basis function, we can finally write the  original weakform as appears in the Vulpes code,
```math
- \sum_{e\in\mathcal{F}_h\cup\mathcal{F}_h^{\mathcal{B}}} \int_e  \{\!\{\nabla u\}\!\}\cdot [\![v]\!] + \{\!\{\nabla v\}\!\}\cdot [\![u]\!] \, ds = \sum_{K\in\mathcal{T}_h} \text{IA}^K + (\text{IA}^K)^t + \sum_{K\in\mathcal{T}_h} \sum_{e\in K } \text{IAn}^K_e + (\text{IAn}^K_e)^t, 
```
 This is the formulation implemented in Vulpes.

## 3) Formulation Used in Vulpes

From [examples/assembly/laplacian/01_assemble_lapl_dg_2d.cpp](examples/assembly/laplacian/01_assemble_lapl_dg_2d.cpp), Vulpes assembles the Laplacian with modal DG basis and the manufactured solution

```math
u(x,y)=\sin(2\pi x)\sin(2\pi y),
\qquad
f(x,y)=8\pi^2\sin(2\pi x)\sin(2\pi y).
```

### Core weak-form terms in code

The file defines the following expressions (symbol names in parentheses):

- Volume stiffness:
```math
\int_K \nabla u\cdot\nabla v\,dx
```
(wf_stiff)

- Interior/boundary consistency term on current cell block:
```math
\int_{\partial K} bc\,(\nabla u\cdot n)\,v\,ds
```
(wf_IA), with
```math
bc =
\begin{cases}
-\tfrac12 & \text{if face has neighbor (interior)},\\
-1 & \text{if boundary face}.
\end{cases}
```

- Penalty term on current cell block:
```math
\int_{\partial K} \gamma\,u\,v\,ds
```
(wf_SA), where $\gamma$ is created as a penalty expression with scaling proportional to polynomial order (configured with factor 10.0 in the example).

- Neighbor coupling consistency term:
```math
\int_e \tfrac12\,(\nabla u\cdot n)\,v_{\text{neigh}}\,ds
```
(wf_IAn)

- Neighbor coupling penalty term:
```math
-\int_e \gamma\,u\,v_{\text{neigh}}\,ds
```
(wf_SAn)

- Volume RHS:
```math
\int_K f v\,dx
```
(wf_F)

- Dirichlet boundary RHS contribution:
```math
\int_{\partial K\cap\partial\Omega} u_{\text{exact}}\,(\gamma v - \nabla v\cdot n)\,ds
```
(wf_F_dirichlet)

### Assembled algebraic operators

The matrix and vectors are assembled as:

- Global operator:
```math
A = K + IA + IA^t + SA + IAn + IAn^t + SAn,
```
with block insertions over local cell dofs and neighbor-cell dofs.

In the Vulpes implementation, $IA^t$ and $IAn^t$ are assembled explicitly as
transpose insertions of the corresponding local face blocks (equivalently,
swapping test/trial roles in those terms).

Concretely, two things must happen simultaneously to assemble a transposed
contribution correctly:

1. **Local block transposition** — the raw local matrix buffer is reinterpreted
   in row-major order instead of the default column-major order. Because Eigen
   stores matrices in column-major by default, passing the same data pointer
   with `la::RowMajor` to `insertValues` causes PETSc to read the buffer as the
   transpose of the column-major matrix. This transposes the local block values.

2. **Global index swap** — for an off-diagonal block, the row and column dof
   index arrays must also be swapped. For example, `IAn` is inserted at global
   position (iin, ii) (neighbor dof rows, current-cell dof columns). Its
   transpose `IAn^t` must be inserted at (ii, iin). Transposing only the local
   block without swapping the index arrays would transpose the block in place at
   the same global position, which is **not** the global matrix transpose.

In summary: assembling the transpose of a local contribution requires both
`la::RowMajor` on the data buffer **and** swapped row/column index arrays.

- Right-hand side:
```math
\mathrm{rhs} = F + F_{\text{Dirichlet}}.
```

The code also builds:

- $M_{prj}$ (mass-like projection matrix),
- $\mathrm{rhs}_{exact}$ (for projection of exact solution),
- $\mathrm{rhs}_{const}$ (for constant-mode handling).

### Periodic case handling in Vulpes

If the mesh is periodic, the discrete Laplacian has a constant null space. The implementation:

1. Pins one dof (constant mode of cell 0) in $A$ and sets corresponding rhs entry to zero.
2. After solving, enforces equal mean between numerical and exact projected solutions via a dedicated routine.

This removes the arbitrary additive constant and allows consistent error computation.

### Practical interpretation

The implemented form is an interior-penalty DG Laplacian where:

- the $bc$ coefficient reproduces the interior ($-1/2$) versus boundary ($-1$) consistency scaling,
- the penalty term enforces stability and weak boundary conditions,
- neighbor terms are assembled explicitly using face-neighbor couplings.

So the code realizes a standard IPDG/SIPG-style discretization written in a cell-wise block assembly style suitable for polygonal meshes.
