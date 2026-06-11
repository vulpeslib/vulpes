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

## Part II: Nonlinear Rotating SWE (Roadmap)

### 6. Target Equations

The nonlinear rotating SWE in **vector-invariant form** with variables
`(h, u, v)` are:

- In the linear solver, `h` denotes the depth perturbation about the rest
  depth `h0`.
- In the nonlinear solver, `h` denotes the total depth.

To avoid ambiguity, the nonlinear checklist below always uses `h` for the total
depth and reserves `h0` for the constant reference depth.

```
dt h + div(h u) = 0,
dt u + q (k x h u) + d_x B = 0,
dt v + q (k x h u)_y + d_y B = 0,
```

where

```
B = g h + (1/2)(u^2 + v^2)   (Bernoulli function),
q = (zeta + f) / h            (potential vorticity),
zeta = d_x v - d_y u          (relative vorticity).
```

In component form the momentum equations are

```
dt u  -  q h v  +  d_x B = 0,
dt v  +  q h u  +  d_y B = 0.
```

**Why vector-invariant, not conservative `(h, hu, hv)`.** The conservative
form does not discretely preserve geostrophic balance or absolute vorticity.
The `balanced_jet` benchmark is exactly the geostrophic-balance test that the
conservative form is known to fail (Ricardo, Lee & Duru 2023). The
velocity-based form is the least-disruptive continuation of the linear
`(h, u, v)` solver and is used in all modern geophysical dynamical cores.

**Relation to the linear solver.** At small amplitude about a rest state
(`h = h0 + h'`, `u, v` small), `q ~ (f + zeta) / h0 ~ f/h0` (Coriolis
dominates), `hu ~ h0 u`, and `B ~ g h'`. The momentum equations reduce to
`dt u - (f/h0) h0 v + d_x(g h') = 0`, i.e., exactly the linear operator
`A_wave + C` already assembled. The mass equation `dt h + h0 div u = 0`
matches the `(1,2)` and `(1,3)` couplings in `A_wave`. The entire linear
solver is the small-amplitude limit of the nonlinear system.

---

### 7. What Carries Over

| Aspect | Linear solver | Nonlinear target |
|--------|---------------|-----------------|
| Variables | `(eta, u, v)` depth anomaly and velocity perturbations | `(h, u, v)` total depth and velocity |
| Mesh / FE space | polytopal modal DG | unchanged |
| Mass matrix `M` | constant, block-diagonal | unchanged |
| Operator | precomputed matrices `A_wave + A_adv + C` | state-dependent residual `R(h, u, v)` |
| Volume terms | constant-coefficient weak forms | quadratic terms evaluated at quad points |
| Face fluxes | constant Godunov + upwind matrices | state-dependent per-face, same central+dissipation structure |
| Coriolis | separate `C` matrix | absorbed into PV coupling `q h v` |
| Time integrator | explicit RK4 with fixed `dt` | needs SSP-RK, spatially-varying CFL |
| Assembly skeleton | cell/face/diag/neigh loops | same loops; coefficients become state-dependent |

---

### 8. Nonlinear Implementation Checklist

The steps below are ordered by dependency. Treat them as a concrete
implementation checklist rather than a speculative roadmap.

- [x] NL-0. Add the missing coefficient expressions needed by the residual
  path. (P1 scale/shift, P2 grad_proj, P3 component/perp done; P4 division
  dropped -- h cancels in all residual terms; PV diagnostic uses existing path.)
- [x] NL-1. Keep the generic RHS path in place and wire `nonlinear_swe` into
  `DGAssembly::evalRHS`.
- [ ] NL-2. Implement the mass equation residual.
- [ ] NL-3. Implement the Bernoulli gradient coupling.
- [ ] NL-4. Implement the PV / rotational coupling.
- [ ] NL-5. Upgrade the time integrator only if the nonlinear runs justify it.
- [ ] NL-6. Add only the stabilizations needed for the smooth benchmark set.
- [ ] NL-7. Add targeted tests for each residual block before connecting the
  full benchmark loop.

Diagnostics are intentionally left on the current path for now; they do not
need to block the residual implementation.

---

#### Assembly realization decisions (2026-06-11)

These fix HOW the residual is assembled. The per-step continuous weak forms in
NL-2/3/4 are unchanged; this records the discrete realization and the scheme
choice. The long analysis lives in `swe_linear_vs_nonlinear_assembly.md`
section 10.

- **Storage / integrator.** Single blocked state `U = (h, u, v)` and blocked
  operators, required by the target `vulpes::timeintegration` DIRK-IMEX
  integrator: its implicit stage forms and solves the COUPLED `(M + h a L)`,
  and the wave operator `L` has off-diagonal `h <-> div(u,v)` blocks, so it is
  not separable into scalar solves. "Scalar" therefore applies to the weak-form
  vocabulary, not to storage. (The mass `M = I_3 (x) M_scalar` is separable;
  the implicit operator is not.)

- **Block writing.** Value/source blocks are written in one pass via
  `inner(make_vec(R_h, R_u, R_v), V3)` against `TestFunction<FS, 0, 3>` --
  a different density per block. `fe::field_component` (completed and tested
  2026-06-11, tests 18-20) is NOT used for the momentum: it replicates ONE
  scalar form into every field block, whereas the momentum components differ
  (`R_u = (zeta+f) v - d_x B`, `R_v = -(zeta+f) u - d_y B`). `field_component`
  is a correct general primitive, useful only where the same scalar operator
  applies identically across fields -- which the SWE residual never contains.

- **Volume form = WEAK** (`int_K F . grad(phi)` + numerical flux), retained.
  Switching to strong/value form would let the whole volume residual be a single
  `inner(make_vec(...), V3)` pass, but it is a deliberate SCHEME change, not a
  cleanup: in DG the strong/weak choice is structural (every interior face
  carries the numerical-flux term), weak == strong only for exact quadrature AND
  a linear flux; the quadratic SWE flux aliases differently between the two; the
  split/entropy-stable forms that reconcile them need tensor-product SBP
  operators that do NOT exist on Voronoi polygons (see the recommendation in
  section 12); and a `grad_proj`-based strong form differentiates the L2-
  PROJECTED flux `div(P F)`, discarding the flux's high modes -- a different
  discretisation, not an equivalent one. Strong/value form is kept as a
  documented FUTURE option (the real assembly-fusion speedup), to be evaluated
  on its own terms: quadrature degree for the quadratic flux, conservation
  (face flux-difference must telescope), and agreement with the weak result.

- **Phase-3 refactor = behavior-preserving.** Extract `h, u, v` and project
  `B`, `zeta` ONCE per stage and share them across the NL-2/3/4 assemblies; keep
  the existing flux and the scalar-block-0 + `addComponent` scatter. Chosen so
  the current nonlinear instability is reproduced bit-for-bit on cleaner code
  and can then be investigated as the real bug rather than one moved by the
  refactor.

- **assembleSystem split (done).** Mass and scalar diagnostics (T_x, T_y,
  M_scalar) are always assembled; the linear operator (wave / advection /
  Coriolis, each parameter-gated) is assembled only for `linear_swe`. The
  `equation_set` is now restricted to `{linear_swe, nonlinear_swe}` with
  fail-fast validation.

---

#### Step NL-0 (prerequisite): fe_expression toolbox -- DONE

Added to `fe_expr_op.hpp` / `fe_expr_func.hpp` / `fe_expr_unary.hpp` / `fe_expr_vector.hpp`:

- `make_vec(e0, ..., eN-1)` -- assemble N scalar coefficient expressions into an N-vector.
- `c * expr`, `expr * c` (`FeExpressionScale`) -- scalar or vector scaling.
- `expr + c`, `c + expr`, `expr - c`, `fe::shift(c, expr)` (`FeExpressionShift`) -- scalar and vector shift.
- `grad_proj(vec, fe_space, dof_handler)` (`FeGradProjectionExpr`) -- physical gradient of a projected DG field at quadrature points.
- `component<K>(vec_coeff)` (`FeExpressionComponentK`) -- fixed-index scalar extraction from a coefficient vector.
- `perp(vec_coeff)` -- 2D perpendicular: `perp((a,b)) = (-b, a)`.
- `grad_test(phi)` (`FeExpressionGradTest`) -- physical gradient of a test basis function as an IsLinearTest vector.

Division (`FeExpressionQuotient`) was not added: `h` cancels in every residual term
(`q * hv = (zeta+f)/h * hv = (zeta+f) * v`). PV as a diagnostic is computed
vertex-level outside the expression layer (`(zeta_vertex + f) / h_vertex`).

Residual volume terms expressible by composition:

```
F       = make_vec(h_proj * u_proj, h_proj * v_proj)        // mass flux
B       = g * h_proj + 0.5 * inner(u_vec, u_vec)            // Bernoulli
zeta    = component<0>(grad_proj(v_vec,...))
        - component<1>(grad_proj(u_vec,...))                 // d_x v - d_y u
NL-2:   inner(F, grad_test(phi_h))                          // mass equation volume
NL-3:   -B * trsymgrad(V_vel)                               // Bernoulli (IBP; trsymgrad = div)
NL-4:   (zeta + f) * inner(perp(u_vec), V_vel)              // PV coupling
```

All primitives tested in `test_expr_nonlinear.cpp` and `test_expr_vector.cpp`
(analytical cell-0 checks).

---

#### Step NL-1: Residual infrastructure -- DONE

`RK4Integrator` now accepts a generic `RHSFunc` callable for `M dU/dt = F(U,t)`.
The full general form `M dU/dt + L_imp*U = L_exp*U + R(U,t) + f(t)` is supported
via optional components; `L_imp` is reserved for a future IMEX path without
interface change.

`DGAssembly::evalRHS(u, t, rhs)` is the callable for the linear case:
sets `rhs = (A_wave + A_adv + C) * u`. For the nonlinear extension, replace or
augment this method with the state-dependent residual (no change to the
integrator interface).

The legacy constructor `RK4Integrator(t0, tf, dt, u0, M, A, force)` is kept for
backward compatibility; it delegates to the general constructor.

Implementation note: this step is done already. Keep it unchanged unless a new
residual interface forces a targeted follow-up.

---

#### Step NL-2: Mass equation

**What.** Discretise `dt h + div(h u) = 0`, where `h` is the total depth.

**Continuous weak form.**  Multiplying by a test function `phi` on cell K and
integrating by parts on the divergence:

```
int_K dt(h) phi dK = int_K F . grad(phi) dK  -  int_{dK} F_hat . n * phi dA
```

where `F = (h u, h v)^T` is the nonlinear mass flux and `F_hat` is the
numerical flux at each face.

**Numerical flux: central (no dissipation).**

On each interior face e shared by cells K^- (interior) and K^+ (neighbor),
with outward normal n pointing from K^- to K^+:

```
F_hat . n = (1/2) (F^- + F^+) . n
          = (1/2) (h^- u^- + h^+ u^+) . n
```

so the face contribution to cell K^-'s equation is:

```
-int_e F_hat . n * phi dA = -(1/2) int_e (F^- + F^+) . n * phi dA
```

**DG assembly convention (per-cell loop).**  When processing cell K, only K's
own coefficient F^- = F_K is available.  The K^+ term comes from the symmetric
contribution when the loop processes the neighboring cell. This gives the
standard vulpes split:

```
diag contribution (K -> K):
  -(1/2) int_e F_K . n * phi dA       (subtract from K's equation)

neigh contribution (K -> K^+):
  +(1/2) int_e F_K . n * phi dA       (add K's flux to neighbor's equation)
```

When the neighbor cell K^+ is subsequently processed, it contributes:
```
  -(1/2) int_e F_{K^+} . (-n) * phi_{K^+}  (to K^+'s diag)
  +(1/2) int_e F_{K^+} . (-n) * phi_K      (to K's neigh)
```
Because n_{K^+} = -n_K, these reproduce the correct central flux sum on each
equation.

**Summary: volume + face terms per cell K.**

```
volume  (K -> K):   +int_K        F_K . grad(phi_h) dK          [new: flux_vol_test]
face diag (K -> K): -(1/2) int_e  F_K . n * phi_h dA            [F.n is IsNothing]
face neigh(K -> K+):+(1/2) int_e  F_K . n * phi_{K^+} dA        [manually insert into neigh DOFs]
```

**Boundary faces:** for now use `F_hat = F^-` (interior-only, no neighbor
contribution). In the smooth benchmark set (periodic domain) there are no true
boundary faces.

**Key decision: start with central flux, add LLF dissipation only if required.**
The original plan recommended LLF upwind as the default. On reflection, the
smooth geophysical benchmarks (balanced jet, unstable jet) have no near-dry
states or shocks. Central is sufficient for the first implementation; LLF is
added in NL-6 only if the smooth benchmarks show rotational instability.

---

#### Step NL-3: Bernoulli gradient coupling

**What.** Discretise `d_x B` and `d_y B` in the momentum equations, where
`B = g h + (1/2)(u^2 + v^2)` and `h` is total depth.

Volume (Bernoulli gradient as a flux):

```
int_K B d_x phi_u  +  int_K B d_y phi_v   (after integration by parts)
```

The Bernoulli function `B` is quadratic in the state: compute it at each
quadrature point from `h_q, u_q, v_q`.

**Key decision: numerical flux for B.**

- Central: `F_B = {{B}} n`. Natural for a gradient term (no characteristic
  direction); commonly used in energy-stable DG formulations.
- Central + LLF stabilisation: add `(alpha_B / 2) [[u . n]]` with speed
  `alpha_B = max(sqrt(g h^-), sqrt(g h^+))`. Adds gravity-wave upwinding.

Recommended starting point: **central flux**. The target regime is smooth and
geostrophically balanced, so the main requirement is consistency rather than
heavy dissipation. If a small amount of numerical damping is needed, add a
very mild gravity-wave LLF term only after verifying that the central flux is
not sufficient.

**Aliasing note.** `B` is quadratic in the state. At polynomial order `p`, the
volume integrand is degree `2p+1` (gradient of degree `2p` applied to degree
`p` test function). Use over-integration for the nonlinear terms from the
start; it is the cheapest and most predictable stabilization for this smooth
benchmark set.

---

#### Step NL-4: PV/rotational coupling

**What.** Discretise `q h v` and `q h u` in the momentum equations, where
`q = (zeta + f) / h` and `zeta = d_x v - d_y u`.

The `h` cancels: `q * hv = ((zeta+f)/h) * hv = (zeta+f) v`. No division needed.

Volume term (momentum equation, u-component):

```
-int_K (zeta + f) v phi_u
```

where `zeta = component<0>(grad_proj(v_vec)) - component<1>(grad_proj(u_vec))`
is evaluated locally from cell DOFs at each quadrature point via `grad_proj`.

**Vorticity for the residual: local `grad_proj` (Option A).**
`grad_proj` gives `zeta_K = d_x v - d_y u` directly from the cell DOFs at each
quadrature point. Simple, no extra solve per RK stage, and the error stays inside
the volume integral where the quadrature order controls accuracy. This is the
right choice for the residual.

**Vorticity for diagnostics: existing global L2 projection.**
`computeVorticity()` projects `zeta` globally onto the DG space via the
pre-assembled `T_x`, `T_y` stiffness matrices and a scalar mass solve. This
gives a smooth, inter-cell-continuous field suitable for VTK output. PV as a
diagnostic then follows: `q_vertex = (zeta_vertex + f) / h_vertex` computed
pointwise at submesh vertices (same pattern as KE). No new infrastructure needed.

**Key decision: numerical flux for the PV term.**

The PV term is a lower-order source; it does not drive acoustic waves and the
target regime is smooth. A safe baseline is **central flux with no
dissipation**:

```
F_rot = {{ (zeta + f) v }} n_u   (for u-component)
```

Add LLF-type dissipation `(alpha_rot / 2) [[u]] with alpha_rot ~ |u_n|` only
if the scheme shows rotational instability. For the intended benchmark set,
this should be unnecessary.

**Linear limit check.** When `h = h0`, `zeta << f`, `u, v << c`:
`(zeta+f) v ~ f v`, which is exactly the Coriolis term `+f v phi_u` in the
linear operator `C`. The nonlinear PV coupling reduces to `C` in the linear
limit -- a concrete correctness test.

---

#### Step NL-5: Time integration upgrade

**What.** Replace the current explicit RK4 with SSP-RK3 (Shu-Osher) or SSP-RK4.
SSP methods preserve monotonicity properties (TVD/positivity) that RK4 does
not, which matters once limiters are active.

The CFL constraint becomes spatially varying:

```
dt <= CFL * h_min / ((2p+1) * max_K(|u| + sqrt(g h)))
```

where the max runs over all cells at each time step.

**Key decision: which SSP-RK variant.**

- SSP-RK3 (Shu-Osher): 3 stages, 3rd-order, classical choice for DG.
  Optimal SSP coefficient. Widely used.
- SSP-RK4 (Gottlieb-Shu-Tadmor): 4 stages, 4th-order. Better accuracy per
  CFL step but more stage evaluations. Worth considering for high-order DG
  (`p >= 3`) where the spatial error dominates.

For now `p <= 3` and smooth flows: **SSP-RK3** is sufficient and standard.
If the implementation remains strictly smooth and does not add a positivity
limiter, RK4 can stay in place longer; this upgrade is optional rather than
mandatory for the first nonlinear milestone.

---

#### Step NL-6: Robustness additions (incremental)

Add in this order, stopping as soon as the smooth benchmark set is stable:

1. **Over-integration.** Increase quadrature order for the nonlinear volume
  terms (`B` quadratic, `q h v` quadratic in `u, v`). This is the primary
  stabilization for the intended smooth regime and should be enabled by
  default.
2. **Flux consistency checks.** Keep the mass and Bernoulli fluxes centered
  unless a benchmark shows drift that is clearly traceable to underintegration
  or a sign error. Smooth balanced states should not need added dissipation.
3. **Positivity limiter (deferred).** A Zhang-Shu limiter is only relevant if
  future work introduces near-dry states or very strong transients. It is not
  required for the current benchmark set and can stay out of the first
  implementation pass.
4. **Entropy correction (deferred).** Only consider an Abgrall-style correction
  if a smooth benchmark exhibits a persistent entropy drift that cannot be
  attributed to quadrature order or a residual bug.
5. **Shock limiting (not in scope).** Shock or discontinuity limiting is not
  expected to be necessary for the present applications and should not be
  added as part of this phase.

For the current problem class, the practical stabilization package is simply:
central fluxes, over-integration, and careful regression tests on the smooth
balanced and wave benchmarks.

---

### 9. Nonlinear Validation Benchmarks

#### `balanced_jet` (linear benchmark, carried forward)
The geostrophically balanced jet is an exact steady state of the nonlinear
system too (for `u = u(y)`, `v = 0`, all x-derivatives vanish and the
nonlinear terms are identically zero). So `balanced_jet` also validates the
nonlinear solver: spurious drift at refinement measures discretisation error
in the geostrophic balance, not nonlinear effects.

#### `unstable_jet`
Balanced jet + two Gaussian bumps (Peixoto & Schreiber 2019, eq. 44):

```
h_p = 0.01 h0 [exp(-k d1) + exp(-k d2)],
d_i = (x-xi)^2 / Lx^2 + (y-yi)^2 / Ly^2,   k = 1000,
(x1, y1) = (0.85 Lx, 0.75 Ly),   (x2, y2) = (0.15 Lx, 0.25 Ly).
```

In the linear solver this benchmark only radiates inertia-gravity waves
(no roll-up). Barotropic instability and vortex roll-up require nonlinear
advection of the perturbation by the jet; this is the primary qualitative
target once NL-1 through NL-4 are in place.

---

### 10. Key Open Decisions (summary)

| Decision | Chosen |
|----------|--------|
| Residual structure | method on `DGAssembly` |
| Mass flux (NL-2) | central; LLF added in NL-6 only if smooth benchmarks require it |
| Bernoulli flux (NL-3) | central |
| PV flux (NL-4) | central |
| Vorticity for residual (NL-4) | local `grad_proj` -- no extra solve per RK stage |
| Vorticity for diagnostics | global L2 projection via `computeVorticity` (smoother, existing path) |
| PV diagnostic | `(zeta_vertex + f) / h_vertex` at submesh vertices, outside FE expression layer |
| Time integrator | RK4 for now; upgrade to SSP-RK3 in NL-5 only if limiters become necessary |
| Aliasing | over-integration for nonlinear volume terms |
| Entropy stability | none initially |

### 11. Concrete Implementation Order

1. [x] NL-0: coefficient-expression primitives (`make_vec`, `grad_proj`, `component`, `perp`, `grad_test`, scale/shift).
2. [x] NL-1: generic `evalRHS` callable wired into `DGAssembly`; `RK4Integrator` accepts a general RHS function.
3. [ ] NL-2: mass equation residual -- volume `inner(F, grad_test(phi_h))` + central face flux.
4. [ ] NL-3: Bernoulli gradient coupling -- volume `-B * trsymgrad(V_vel)` + central face flux.
5. [ ] NL-4: PV/rotation coupling -- `(zeta+f) * inner(perp(u_vec), V_vel)` with local `grad_proj` vorticity.
6. [ ] Validate on `balanced_jet` (steady state, nonlinear); then `unstable_jet` (roll-up).
7. [ ] NL-5/6: time integrator upgrade and robustness additions only if benchmarks require them.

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
