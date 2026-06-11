# Linear and Nonlinear Rotating SWE on Polytopal DG Meshes

Author: Pedro Peixoto <ppeixoto@usp.br>

---

## Part I: Linear Rotating SWE Solver (reference)

This part documents the completed linear solver: the equations it approximates,
the DG discretisation, and the benchmark suite.

---

### 1. Governing Equations

We solve the linearised rotating shallow water equations about a rest state of
uniform depth `h0`, constant background velocity `u_0 = (U0, V0)`, and constant
Coriolis parameter `f` (f-plane). The prognostic state is the perturbation
`U = (h, u, v)^T`. The system is

```
dU/dt + Ax dU/dx + Ay dU/dy = S U,
```

with flux Jacobians

```
Ax = | U0  h0   0 |    Ay = | V0   0   h0 |
     | g   U0   0 |         |  0  V0    0 |
     | 0    0  U0 |         | g    0   V0 |
```

and Coriolis source

```
S = |  0   0   0 |    S U = (0,  f v,  -f u)^T.
    |  0   0   f |
    |  0  -f   0 |
```

The special case `U0 = V0 = 0`, `f = 0` recovers the gravity-wave-only system.

#### Additive splitting of the Jacobians

The Jacobians split into an advection part and a wave part:

```
Ax = U0 I + Ax_wave,    Ay = V0 I + Ay_wave.
```

The normal Jacobian on a face with outward normal `n = (nx, ny)` is

```
A(n) = (u_0 . n) I + A_wave(n).
```

Two consequences of this structure drive the whole design:

- Advection is a scalar multiple of the identity: `(u_0 . n) I` advects all
  three components `h, u, v` at the same speed `u_0 . n`. This is scalar
  upwind advection applied component-wise.
- Coriolis has no spatial derivative and does not enter the Riemann problem.
  It is a volume source only.

---

### 2. Operator Decomposition

The semi-discrete system is

```
M dU/dt = (A_wave + A_adv + C) U,
```

where each matrix corresponds to one physical effect:

| Operator  | Physics             | Volume term                              | Face term                      |
|-----------|---------------------|------------------------------------------|-------------------------------|
| `A_wave`  | Gravity waves       | `int_K A_wave(nabla) U . V`              | Godunov: central + dissipation |
| `A_adv`   | Background velocity | `int_K (u_0 . nabla phi) w` (x3 diagonal)| Scalar upwind (x3 diagonal)   |
| `C`       | Coriolis            | `+f<v,phi_u> - f<u,phi_v>`               | None                          |

The three matrices are assembled separately. The explicit RK4 integrator applies
their sum via repeated `vmultAdd`; no combined matrix is materialised. This
keeps an IMEX split (wave + Coriolis implicit, advection explicit) reachable
without re-assembly.

---

### 3. DG Weak Forms

Let `phi` be a scalar DG test function on cell `K`, and write the three-field
test function as `Phi = (phi_h, phi_u, phi_v)`.

#### 3.1 Gravity-wave operator A_wave

Volume (integration by parts on the flux divergence):

```
wf_cell = - int_K [h0*(u phi_h,x + v phi_h,y)
                  + g*(h phi_u,x)
                  + g*(h phi_v,y)]
```

Face (Godunov: central part + upwind dissipation):

```
F_wave_num(n) = (1/2) A_wave(n) (U^- + U^+)
              + (1/2) |A_wave(n)| (U^- - U^+)
```

where `|A_wave(n)|` is assembled from the eigenstructure of `A_wave(n)`
(eigenvalues +c, -c, 0 with `c = sqrt(g h0)`). The face integrals split into
a diagonal block (same-cell DOFs) and a neighbour block (adjacent-cell DOFs).

#### 3.2 Advection operator A_adv (active when |u_0| > 0)

The scalar upwind flux for a component `w` with advection speed `u_0 . n` is

```
F_adv(w^-, w^+; n) = beta^+ w^- + beta^- w^+,
    beta^+ = max(u_0 . n, 0),  beta^- = min(u_0 . n, 0).
```

Built via `assemble::dg::createUpwindFlux<dim>(u_0_callable)` applied to each
of the three diagonal blocks `(h,h), (u,u), (v,v)`.

Volume (same constant `u_0` for all three fields):

```
wf_adv_cell = int_K w (u_0 . nabla phi)   [for w in {h, u, v}]
```

#### 3.3 Coriolis operator C (active when f != 0)

Volume only; skew-symmetric (energy-conserving):

```
wf_coriolis = + f * int_K v phi_u
              - f * int_K u phi_v
```

Contributes to two off-diagonal blocks: `(u_test, v_trial)` and
`(v_test, u_trial)`.

---

### 4. Benchmarks

All benchmarks run on the periodic unit square `[0,1]^2` with the `linear_swe`
equation set. The exact solution is used to measure convergence unless noted.

#### `linear_plane_wave`
Combined x+y gravity wave, `f = 0`, `u_0 = 0` (or non-zero for Galilean shift).
IC: `h = sin(2pi x) + sin(2pi y)`, `u = v = 0`.
Exact solution at time `t`:

```
h = [sin(2pi(x-U0 t)) + sin(2pi(y-V0 t))] cos(omega t),
u = -sqrt(g/h0) cos(2pi(x-U0 t)) sin(omega t),
v = -sqrt(g/h0) cos(2pi(y-V0 t)) sin(omega t),
    omega = 2 pi c,  c = sqrt(g h0).
```

Tests the wave operator and the Galilean shift from `A_adv`.
`T_final = 1/c` (one period, returns to IC).

#### `linear_inertia_gravity_wave`
Poincare (inertia-gravity) wave, `f != 0`.
Dispersion relation: `omega_P^2 = g h0 k^2 + f^2` with `k = 2 pi`.
Sum of x-mode and y-mode Poincare waves, each Galilean-shifted.
Exact solution (x-mode, phase `phi_x = k(x - U0 t) - omega_P t`):

```
h_x = (h0 k / omega_P) cos(phi_x),
u_x =  cos(phi_x),
v_x = (f / omega_P) sin(phi_x).
```

Tests the Coriolis operator C.
`T_final = 2 pi / omega_P` (one Poincare period).

#### `geostrophic_steady_state`
Geostrophically balanced vortex; exact solution = IC (steady).
IC from stream function `psi = (1/2pi) cos(2pi x) cos(2pi y)`:

```
h = -(f / (g 2pi)) cos(2pi x) cos(2pi y),
u = -cos(2pi x) sin(2pi y),
v =  sin(2pi x) cos(2pi y).
```

Tests that C preserves a geostrophic steady state. Galilean-shifted when
`u_0 != 0`. Requires `f != 0`.

#### `balanced_jet` (Peixoto & Schreiber 2019, sec. 6.3)
Geostrophically balanced zonal jet; exact solution = IC (steady).
IC:

```
u(y) = jet_u0 * sin^81(2 pi y),   v = 0,
h_bal(y) = -(f/g) * int_0^y u(s) ds.
```

The integral is computed by trapezoidal quadrature on a 2000-pt grid
(no closed form for power 81). Periodicity is guaranteed because
`int_0^1 sin^81(2 pi y) dy = 0`.

Measures spurious drift from the geostrophic steady state under refinement.
Nondimensional parameters that match the paper's regime on `[0,1]^2`:
`g=1, h0=1` (wave speed `c=1`), `f=4` (Ro ~ 0.1), `jet_u0=0.1` (Fr ~ 0.1).

#### `cosine_pulse`
Cosine-bump depth IC, no exact solution. Used as a qualitative smoke test and
for visual inspection of wave dispersion and conservation properties.

#### `linear_adv_h_const_non_div`
Constant depth, divergence-free velocity IC. Pure scalar advection exact
solution (Galilean shift). Tests `A_adv` in isolation.

---

### 5. Implementation Notes

- Assembly lives in `swe_assembly.hpp`. The three operators are assembled as
  separate PETSc matrices and summed in the RK4 integrator.
- `A_adv` is assembled only when `|u_0| > 0`; `C` only when `f != 0`.
- CFL uses the sum `|u_0| + c` (not the max), which is the correct bound for
  the Godunov + upwind splitting.
- The mass matrix is block-diagonal (scalar `M` repeated for each field).
  The linear solver for the L2 projection uses a sparse LU factorisation.
- All benchmarks measure the L2 error in two ways: matrix-based (using the
  assembled mass matrix) and integration-based (Gauss quadrature directly).

---

## Part II: Nonlinear Rotating SWE Solver

This part documents the completed nonlinear solver: the equations it
approximates, the DG discretisation, the assembly structure, and the
benchmark suite.

---

### 6. Governing Equations

The nonlinear rotating SWE in **vector-invariant form** with state `(h, u, v)`:

```
dt h + div(h u)          = 0,
dt u - (zeta + f) v + d_x B = 0,
dt v + (zeta + f) u + d_y B = 0,
```

where `h` is the total fluid depth (not a perturbation), `u = (u, v)` is the
depth-averaged horizontal velocity, and:

```
B    = g h + (1/2)(u^2 + v^2)     (Bernoulli function),
zeta = d_x v - d_y u               (relative vorticity),
q    = (zeta + f) / h              (potential vorticity).
```

The momentum equations are the vector-invariant form of `D_t u + f k x u =
-grad B`; the `h` in the Coriolis flux `q h v = (zeta+f) v` cancels exactly
so no division by depth ever appears in the residual.

**Why vector-invariant, not conservative `(h, hu, hv)`.** The conservative
form does not discretely preserve geostrophic balance. The `balanced_jet`
benchmark is the canonical geostrophic-balance test that the conservative
form fails (Ricardo, Lee & Duru 2023). The velocity-based form is the standard
choice in geophysical dynamical cores and the natural nonlinear extension of
the linear solver variables.

**Relation to the linear solver.** At small amplitude about a rest state
(`h = h0 + h'`, `u, v` small, `zeta << f`):
- `(zeta + f) v ~ f v`, exactly the Coriolis coupling in `C`;
- `d_x B ~ g d_x h'`, the pressure gradient in `A_wave`;
- `div(h u) ~ h0 div(u)`, the divergence coupling in `A_wave`.

The entire Part I linear solver is the small-amplitude limit of Part II.

---

### 7. What Carries Over from the Linear Solver

| Aspect              | Linear solver                          | Nonlinear solver                          |
|---------------------|----------------------------------------|-------------------------------------------|
| State variables     | `(h', u, v)` -- perturbation + velocity | `(h, u, v)` -- total depth + velocity   |
| Mesh / FE space     | polytopal modal DG, order p            | unchanged                                 |
| Mass matrix `M`     | `I_3 (x) M_scalar`, constant          | unchanged                                 |
| Spatial operator    | assembled `A_wave + A_adv + C`         | matrix-free residual `R(h, u, v)` per stage |
| Volume integrals    | constant-coefficient bilinear forms    | quadratic coefficients at quadrature points |
| Face fluxes         | Godunov + scalar upwind matrices       | state-dependent per-face, same diag/neigh loop |
| Coriolis            | separate `C` matrix                    | absorbed into PV term `(zeta+f) v`        |
| Assembly skeleton   | cell/face/diag/neigh loops             | same loops; coefficients become state-dependent |
| Time integrator     | explicit RK4                           | explicit RK4 (DIRK-IMEX planned, NL-5)    |

---

### 8. Semi-Discrete Form and Assembly Framework

The semi-discrete system is

```
M dU/dt = R(U),     U = (h, u, v)^T,
```

where `M = I_3 (x) M_scalar` is the block-diagonal mass matrix (three copies
of the scalar DG mass matrix, one per field). `R(U)` is the nonlinear residual
evaluated matrix-free at each RK stage.

The residual decomposes into three additive contributions:

```
R(U) = R_h(U) + R_B(U) + R_rot(U),
```

assembled in a single pass over all cells (see Section 11).

**DG field evaluation at quadrature points.** The nonlinear coefficients `B`,
`F = (hu, hv)`, and `zeta` are all functions of the current state `(h, u, v)`.
Each field is available as an `FeExpressionFeProjection` object: given the DG
coefficient vector `h_vec` (the degrees of freedom of `h`), the object
evaluates `h` at any quadrature point `q` on cell `K` by computing

```
h(x_q) = sum_i h_i * phi_i(xi_q),
```

where `phi_i` are the local basis functions and `xi_q` is the reference-space
quadrature point. The expression trees for `F`, `B`, and `absvort = zeta + f`
are built by composing these projection objects with the arithmetic primitives
in the `vulpes::fe` expression library; evaluation is compile-time fused with
no temporary allocations.

---

### 9. Mass Equation Residual (NL-2)

**Equation.** `dt h + div(F) = 0` with `F = (h u, h v)`.

**Continuous weak form.** Multiply by a test function `phi` on cell `K` and
integrate by parts on the divergence:

```
int_K dt(h) phi dK = int_K F . grad(phi) dK - int_{dK} F_hat . n  phi dA,
```

where `F_hat` is the numerical flux.

**Numerical flux: central.** On a face `e` shared by cells `K^-` (own) and
`K^+` (neighbor), with outward normal `n` from `K^-`:

```
F_hat . n = (1/2) (F^- + F^+) . n.
```

**Per-cell loop decomposition.** When cell `K` is processed, only its own flux
`F_K` is available. The contribution of `F_{K^+}` is supplied when the neighbor
is subsequently processed. Expanding the face integral:

```
diag  (K -> K ):  -(1/2) int_e  F_K . n  phi_K   dA
neigh (K -> K+):  +(1/2) int_e  F_K . n  phi_{K+} dA
```

When `K^+` is processed it contributes `-(1/2)(F_{K^+} . (-n)) phi_{K^+}` to
its own diag and `+(1/2)(F_{K^+} . (-n)) phi_K` back to `K`. Since
`n_{K^+} = -n_K` the sum over both sides recovers the full central flux.

**Summary of weak forms assembled per cell K:**

```
wf_vol_h   =  inner(F, grad(phi))                 [volume]
wf_face_dh = -(1/2) inner(F, nrm) * phi           [face, own DOFs]
wf_face_nh = +(1/2) inner(F, nrm) * neigh(phi)    [face, neighbor DOFs]
```

**vulpes expression construction:**

```cpp
auto F        = fe::make_vec(proj.h_proj * proj.u_proj,
                              proj.h_proj * proj.v_proj);
auto wf_vol_h   = fe::inner(F, fe::grad(phi));
auto wf_face_dh = -(half * fe::inner(F, nrm)) * phi;
auto wf_face_nh =  (half * fe::inner(F, nrm)) * fe::neigh(phi);
```

`inner(F, grad(phi))` contracts the vector coefficient `F` against the gradient
of the scalar test function, which is an `IsLinearTest` expression. `neigh(phi)`
evaluates `phi` using the neighbor cell's DOFs; its contribution is stored in a
per-neighbor tensor `m_face_rhs_neigh` and scatter-inserted into the neighbor's
DOF indices by the outer assembly loop.

---

### 10. Bernoulli Gradient Coupling (NL-3)

**Equations.** `dt u + d_x B = 0`, `dt v + d_y B = 0` (ignoring rotation),
with `B = g h + (1/2)(u^2 + v^2)`.

**Continuous weak form.** Integration by parts on the gradient of `B`:

```
int_K d_i B  phi dK = -int_K B  d_i(phi) dK  +  int_{dK} B n_i phi dA.
```

Moving to the RHS (so the sign matches `R_B = -grad B . phi`):

```
int_K B  d_i(phi) dK  -  int_{dK} B_hat n_i phi dA.
```

**Numerical flux: central (own-side value).** Only the own-cell `B_K` is used
when processing cell `K`. The neighbor's contribution is accounted for
symmetrically when that cell is processed, recovering the average `{{B}}`:

```
diag  (K -> K ):  -(1/2) int_e B_K n_i phi_K   dA
neigh (K -> K+):  +(1/2) int_e B_K n_i phi_{K+} dA
```

**Bernoulli function at quadrature points:**

```
B = g * h_q + (1/2) * (u_q^2 + v_q^2).
```

This is quadratic in the state; at DG order `p` the integrand is degree `2p+1`
(degree `2p` coefficient against degree `p` gradient of test function).

**Summary of weak forms per cell K (u- and v-equations):**

```
wf_vol_Bu    =  B * d_x(phi)                 [volume, u-eq]
wf_vol_Bv    =  B * d_y(phi)                 [volume, v-eq]
wf_face_dBu  = -(1/2) B nx * phi             [face diag, u-eq]
wf_face_dBv  = -(1/2) B ny * phi             [face diag, v-eq]
wf_face_nBu  = +(1/2) B nx * neigh(phi)      [face neigh, u-eq]
wf_face_nBv  = +(1/2) B ny * neigh(phi)      [face neigh, v-eq]
```

**vulpes expression construction:**

```cpp
auto B = g_const * proj.h_proj
       + half * (proj.u_proj * proj.u_proj + proj.v_proj * proj.v_proj);
auto nx = fe::spatial_component<0>(nrm);
auto ny = fe::spatial_component<1>(nrm);

auto wf_vol_Bu   = B * fe::spatial_component<0>(fe::grad(phi));
auto wf_vol_Bv   = B * fe::spatial_component<1>(fe::grad(phi));
auto wf_face_dBu = -(half * B * nx) * phi;
auto wf_face_dBv = -(half * B * ny) * phi;
auto wf_face_nBu =  (half * B * nx) * fe::neigh(phi);
auto wf_face_nBv =  (half * B * ny) * fe::neigh(phi);
```

Each equation assembles a scalar rhs vector at block 0 and is then scattered
to the global block (u -> block 1, v -> block 2) by `addComponent`.

---

### 11. PV/Rotation Coupling (NL-4)

**Equations.** The rotation contribution to the momentum RHS:

```
u-eq:  +(zeta + f) v phi_u
v-eq:  -(zeta + f) u phi_v
```

The `h` in `q h v = ((zeta+f)/h) hv` cancels; no division by depth is needed.
This is a **pointwise source term**, not a flux divergence, so there is no
integration by parts and **no face contribution**.

**Relative vorticity.** In the residual, `zeta = d_x v - d_y u` is evaluated
locally per cell using `grad_proj`:

```
zeta_K(x_q) = d_x v_K(x_q) - d_y u_K(x_q),
```

where the derivatives are computed by differentiating the local DG expansion at
the reference-space quadrature point. This requires no extra linear solve per
RK stage; accuracy is controlled by the quadrature order.

For diagnostics (VTK output), `zeta` is projected globally onto the DG space
via the assembled stiffness matrices `T_x`, `T_y` and a scalar mass solve,
giving a smooth field. PV follows pointwise: `q = (zeta + f) / h` at submesh
vertices.

**Absolute vorticity and linear limit:**

```
absvort = zeta + f.
```

When `zeta -> 0` (small amplitude, geostrophic regime), `absvort -> f` and the
rotation terms reduce exactly to the Coriolis operator `C` assembled in Part I:
`+f v phi_u - f u phi_v`. The nonlinear solver contains the linear solver as
its small-amplitude limit, not just numerically but structurally in code.

**Summary of weak forms per cell K (volume only):**

```
wf_vol_Ru =  (absvort * v) * phi     [u-eq]
wf_vol_Rv = -(absvort * u) * phi     [v-eq]
```

**vulpes expression construction:**

```cpp
auto grad_u  = fe::grad_proj(proj.u_vec, m_context.fe_space, m_context.dof_handler);
auto grad_v  = fe::grad_proj(proj.v_vec, m_context.fe_space, m_context.dof_handler);
auto absvort = (fe::spatial_component<0>(grad_v)
              - fe::spatial_component<1>(grad_u)) + f_coeff;

auto wf_vol_Ru =  (absvort * proj.v_proj) * phi;
auto wf_vol_Rv = -(absvort * proj.u_proj) * phi;
```

`grad_proj` differentiates the stored DG coefficients to produce the physical
gradient at quadrature points without an extra projection solve.

---

### 12. Assembly Structure

**Shared projections.** All three residual terms use the same `h`, `u`, `v`
fields. Rather than extracting the components and constructing projection
objects three times per RK stage, they are built once in `NLProjections`:

```cpp
struct NLProjections {
    la::Vector h_vec, u_vec, v_vec;   // scalar DOF vectors, declared first
    ProjExpr   h_proj, u_proj, v_proj; // hold const& to the vectors above

    NLProjections(const la::Vector& u, const DGContext& ctx)
        : h_vec(la::extractComponent(u, ctx.dof_handler, 0)), ...
          h_proj(h_vec, ctx.fe_space, ctx.dof_handler), ...
};
```

The vector members are declared before the projection members so they are
constructed first; the projections bind `const&` to them safely.

**Single integrator pass.** All 11 weak forms (5 volume + 6 face) are
registered with one `WeakFormIntegratorSimplexify`. The integrator performs a
single traversal of all cells and faces, calling `precompute` on shared
projection objects only once per cell. The cell loop then reads all integrals
in one pass:

```cpp
assemble::WeakFormIntegratorSimplexify integrator(
    m_mesh, cell_manager,
    std::tuple(&wf_vol_h, &wf_vol_Bu, &wf_vol_Bv, &wf_vol_Ru, &wf_vol_Rv),
    std::tuple(&wf_face_dh,  &wf_face_nh,
               &wf_face_dBu, &wf_face_dBv, &wf_face_nBu, &wf_face_nBv));

for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
    integrator.integrate(cell_id);
    ...
    rhs_h.insertValues(integrator.getIntegral(&wf_vol_h),  ii);
    rhs_u.insertValues(integrator.getIntegral(&wf_vol_Bu), ii);
    ...
    for (index_t ni = 0; ni < n_neighs; ++ni) {
        rhs_h.insertValues(integrator.getIntegral(&wf_face_nh,  ni), iin);
        rhs_u.insertValues(integrator.getIntegral(&wf_face_nBu, ni), iin);
        rhs_v.insertValues(integrator.getIntegral(&wf_face_nBv, ni), iin);
    }
}
```

**Block constraint and scatter.** The integrator's rhs loop iterates test-block
indices over `[0, NBlocks)` where `NBlocks` is the template parameter of the
test function. All nonlinear weak forms use `TestFunction<FeSpaceType, 0, 1>`
(a single-block function at block 0), so the integrator only writes to block 0.
To place the h, u, and v contributions into their correct slots in the blocked
global rhs vector, each scalar result vector is scattered via `addComponent`:

```cpp
vulpes::la::addComponent(rhs_h, rhs, 0);  // h equation -> global block 0
vulpes::la::addComponent(rhs_u, rhs, 1);  // u equation -> global block 1
vulpes::la::addComponent(rhs_v, rhs, 2);  // v equation -> global block 2
```

The mass solve `M^{-1} R` is applied component-wise using `M_scalar` (the
scalar DG mass matrix), since `M = I_3 (x) M_scalar`.

---

### 13. Diagnostics

Three scalar diagnostic fields are exported alongside each solution snapshot.

**Relative vorticity** (global L2 projection):

```
M_scalar * zeta = T_x * v - T_y * u,
```

where `T_x_{ij} = int_K phi_i d_x(phi_j) dK` is the trial-gradient stiffness
assembled with `grad_contr_block`. Solved with the pre-factored `M_scalar`.
Gives a smooth, element-continuous vorticity field.

**Potential vorticity** (pointwise):

```
q_vertex = (zeta_vertex + f) / h_vertex,
```

computed at submesh vertices after interpolating the projected vorticity and the
depth field.

**Kinetic energy** (pointwise):

```
KE_vertex = (1/2)(u_vertex^2 + v_vertex^2).
```

All three diagnostics use the same submesh-vertex evaluation path and are output
to VTK at each snapshot time.

---

### 14. Validation Benchmarks

All benchmarks run on the periodic unit square `[0,1]^2` with
`equation_set = nonlinear_swe`.

#### `plane_wave` (convergence)
Initial condition: `h = h0 + amp*(sin(2pi x) + sin(2pi y))`, `u = v = 0`.
With `amp << h0` (e.g. `amp = 0.1`, `h0 = 100`) the nonlinear terms are small
and the expected convergence rate is `O(h^{p+1})`. Verified: plane-wave
benchmark passes at expected rate (2026-06-11).

#### `rest_state` (regression)
Constant `h = h0`, `u = v = 0`. Every term of the residual must be exactly
zero. Used as a diagnostic to detect integrator bugs; verified that all RHS
contributions are machine-zero.

#### `balanced_jet` (geostrophic steady state)
Geostrophically balanced zonal jet (see Part I, Section 4). The nonlinear terms
vanish identically for `u = u(y)`, `v = 0`, so the jet is also an exact steady
state of the nonlinear system. Spurious drift at refinement measures
discretisation error in the geostrophic balance.

#### `unstable_jet` (qualitative)
Balanced jet with two Gaussian depth perturbations (Peixoto & Schreiber 2019):

```
h_p = 0.01 h0 [exp(-k d1) + exp(-k d2)],
d_i = (x-xi)^2 / Lx^2 + (y-yi)^2 / Ly^2,   k = 1000.
```

Barotropic instability and vortex roll-up are the primary qualitative targets.
The linear solver only radiates inertia-gravity waves from this IC; the
nonlinear solver should show roll-up of the shear layer.

---

### 15. Open Tasks and Future Directions

**NL-5: DIRK-IMEX time integrator.** The explicit RK4 path is validated.
For operational time steps, the gravity-wave CFL `dt ~ h/(c sqrt(g h0))`
is the binding constraint. A semi-implicit IMEX split -- linear wave terms
implicit, advection and rotation explicit -- lifts this constraint. The
`RK4Integrator` already reserves `L_imp` / `L_exp` hooks for this purpose.
The implicit solve reduces to a scalar Helmholtz problem after Schur
elimination of the velocity, reusing the scalar DG elliptic infrastructure
already present in vulpes.

**NL-6: Stabilization (deferred).** No instability observed on the plane-wave
benchmark. Central fluxes are sufficient for the current smooth test set.
Over-integration (raising quadrature order for the quadratic flux terms) is the
recommended first stabilization if aliasing becomes visible on higher-order
or longer-time runs. LLF dissipation is held in reserve.

**NL-7: Targeted residual tests.** Physics-agnostic analytical checks for
individual residual blocks (analogous to the face-neigh tests in
`test_expr_nonlinear.cpp`). Useful before connecting the full benchmark loop.

**Operator split architecture.** For the full geophysical target the spatial
operator naturally splits:

| Sub-operator      | Treatment            | Assembly form                     |
|-------------------|----------------------|-----------------------------------|
| Linear gravity wave | implicit (IMEX)    | assembled blocked matrix          |
| Rotation + Bernoulli | explicit, matrix-free | NL-3/NL-4 residual              |
| Mass flux         | explicit, matrix-free | NL-2 residual                    |
| Mass solve        | per-component        | scalar `M_scalar` solve           |

Semi-Lagrangian advection (a future option for the advection term) would replace
the Eulerian flux with a departure-point interpolation, leaving the wave and
rotation terms unchanged.

### 12. Literature

**Geophysical/vector-invariant DG:**
- K. Ricardo, D. Lee, K. Duru, *Conservation and stability in a DG method
  for the vector invariant spherical SWE* (2023). arXiv:2303.17120.
  Primary reference for the vector-invariant DG formulation and flux design.
- G. Fu, *A high-order velocity-based DG scheme for the SWE* (2022).
  arXiv:2201.13040. Velocity-based variables, entropy-stable, well-balanced,
  positivity-preserving -- shows the vector-invariant route is not a robustness
  trade-off.
- C. J. Cotter, *Compatible FE methods for geophysical fluid dynamics*,
  Acta Numerica 32 (2023). arXiv:2302.13337. Review of mimetic/compatible FE
  preserving steady geostrophic modes.

**Conservative DG-SWE (Camp 1, fallback for shock/coastal regimes):**
- N. Wintermeyer et al., *Entropy stable nodal DG for the 2D SWE* (JCP 2017).
  arXiv:1509.07096.
- N. Wintermeyer et al., *Entropy stable DG with wet/dry fronts* (JCP 2018).
  arXiv:1804.02221.
- H. Ranocha, *SWE: split-form, entropy stable, well-balanced, positivity
  preserving* (GEM 2016). arXiv:1609.08029.

**Entropy correction (polytopal-compatible route):**
- R. Abgrall, *A general framework for schemes satisfying additional
  conservation relations* (JCP 2018). arXiv:1711.10358.

**Semi-implicit / IMEX (time-stepping forward look):**
- M. Dumbser, V. Casulli, *Staggered semi-implicit spectral DG for the SWE*
  (AMC 2013). Concrete DG template for the IMEX wave-advection split.

**Primary application benchmark:**
- P. S. Peixoto, M. Schreiber, *Semi-Lagrangian Exponential Integration
  with Application to the Rotating SWE* (SIAM J. Sci. Comput. 2019).
  doi:10.1137/18M1206497. Source of the `balanced_jet` and `unstable_jet`
  benchmarks.
