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

- [ ] NL-0. Add the missing coefficient expressions needed by the residual
  path.
- [ ] NL-1. Keep the generic RHS path in place and wire `nonlinear_swe` into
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

#### Step NL-0 (prerequisite): fe_expression toolbox for nonlinear coefficients

**What.** The nonlinear residuals (NL-2/3/4) need a small set of coefficient
expressions evaluated at quadrature points from the current DG solution.
Add the missing primitives and express every residual term by composition.
Do not refactor the diagnostics yet; keep the current vorticity / KE / PV path
as-is until the residual path is stable.

**Design principle.** Build coefficient expressions (`is_bilinear == IsNothing`)
from `FeExpressionFeProjection` of `h, u, v`, then integrate them against
`grad`/`div` of a test function to form a residual. The same expression object
can later be reused for diagnostics, but that is out of scope for this phase.

**Already available:** `make_vec` (Step done), `inner` / `outer` / `+` / `-` /
`*`, `grad` / `symgrad` / `trsymgrad` (test/trial functions only),
`FeExpressionFeProjection` (DG field *value* at quad points),
`FeExpressionFunctionWrapper` (constant / analytic coefficient), unary minus.

**Missing primitives (to add, in dependency order):**

`P1. Scalar scaling and shifts.`
- `c * expr`, `expr * c`, `c + expr`, `expr - c` for `c` a `real_t`
  (or a `fe::constant(c)` coefficient leaf reused with existing `*`, `+`).
- Semantics: pure coefficient, `is_bilinear` inherited from `expr`
  (constant is `IsNothing`). `evaluate` ignores `J, I`.
- Implementation: a tiny `FeExpressionScalarConst` leaf (returns `c`, mirrors
  the constant branch of `FeExpressionFunctionWrapper`) plus `operator*` /
  `operator+` overloads taking a scalar on either side. Cheaper to read than
  hand-rolled lambdas.
- Consumers: KE (`0.5 * ...`), Bernoulli (`g*h`, `0.5*...`), PV (`zeta + f`).

`P2. Gradient of a DG field -- FeExpressionFeProjectionGrad + grad(projection).`
- `grad(h_proj)` returns `Eigen::Vector<double, Dim>` = the physical gradient
  of the projected DG field at each quad point.
- `evaluate(.., q)` returns the cached
  `sum_fn c_fn * fe_values.getGradEval()(fn, q)`; `precompute` fills the cache
  (mirrors `FeExpressionFeProjection::precompute` but uses `getGradEval`
  instead of `basis[fn].evaluate`). `is_leaf = true`, `is_bilinear = IsNothing`,
  `computeUpdateFlags() = UpdateGradients`.
- This is the central new piece: `grad()` today accepts only
  `FeExpressionFunc` (test/trial), and `FeExpressionFeProjection` exposes only
  the value, so there is no way to read the gradient of the *solution*.
- Consumers: vorticity `zeta = d_x v - d_y u`, and any field-gradient
  diagnostic.

`P3. Coefficient component access and perp.`
- `component<K>(vec_coeff)` -> scalar `K`-th entry of a coefficient vector.
  (`FeExpressionComponentDth` extracts the `J`/`I` component of a test/trial
  expression; this is a fixed-index variant for `IsNothing` coefficient
  vectors.)
- `perp(vec_coeff)` -> `make_vec(comp1, -comp0)`, i.e. `k x a` with `k = z-hat`
  (convention: `perp((a, b)) = (-b, a)`; fix the sign once and test it).
- Optional sugar (thin wrappers, can live in the SWE example rather than core):
  `perp_grad(p) = make_vec(-d_y p, d_x p)` from `grad(p)`; a `vorticity(u_proj,
  v_proj)` helper.
- Consumers: vorticity (`component` on the projection gradients),
  rotational coupling (`perp` of the mass flux `h u`).

`P4. Division -- FeExpressionQuotient + operator/.`
- `a / b` for scalar coefficients; `evaluate = a(q) / b(q)`.
- `static_assert` that both operands are `IsNothing` (dividing by a trial/test
  function is nonlinear and not a weak form). Apply a positivity floor
  `max(b, eps)` or assert `b > 0` -- decide with the limiter strategy (NL-6).
- Consumer: PV diagnostic `q = (zeta + f) / h`. The PV *residual* coupling
  cancels the `h` (`q * h u = (zeta + f) u`) and does **not** need division;
  only the output field does.

**How each quantity is expressed once the primitives exist:**

```
u_vec   = make_vec(u_proj, v_proj)                       // velocity coeff
KE      = 0.5 * inner(u_vec, u_vec)                      // (1/2)|u|^2 density
B       = g * h_proj + 0.5 * inner(u_vec, u_vec)         // Bernoulli
zeta    = component<0>(grad(v_proj))
        - component<1>(grad(u_proj))                     // d_x v - d_y u
q       = (zeta + f) / h_proj                            // potential vorticity
F       = make_vec(h_proj * u_proj, h_proj * v_proj)     // mass flux h u
```

Residual volume terms (test/trial supplied by the surrounding form):

```
NL-2 mass:       inner(F, grad(phi_h))                   // buildable TODAY
NL-3 Bernoulli:  -B * trsymgrad(V_vel)                   // IBP; trsymgrad = div
NL-4 rotation:   (zeta + f) * inner(perp(u_vec), V_vel)  // q h u trick, no div
```

(`V_vel` is the 2-component velocity test function `TestFunction<FeSpace, 1, 3>`;
`trsymgrad(V_vel) = d_x phi_u + d_y phi_v`, so `-int_K B div(V_vel)` is exactly
the IBP'd `d_x B`, `d_y B` coupling.)

**Diagnostic projection path.** Keep the current diagnostic implementation for
now. When the residual path is stable, the same coefficient-expression layer can
be used to simplify diagnostics later, but that is not part of this phase.

**Testing.** Extend `test_expr_nonlinear.cpp` with analytical cell-0 checks,
same harness: `grad(projection)` of a linear field gives the constant physical
gradient; `component`/`perp`; `operator/`; and `KE`, `B`, `zeta` on a
manufactured constant/linear state.

**Key decisions (this step):**

- `perp` sign convention: `(-b, a)` vs `(b, -a)`. Pick to match `k x a` with
  `k = +z-hat`; lock with a test.
- Division floor: hard `assert(h > 0)` vs `max(h, eps)`. For the smooth
  benchmark set, start with a strict positivity assertion and keep the floor as
  a later robustness option.
- `vorticity zeta`: local cell evaluation (Option A in NL-4) via
  `grad(projection)` remains the natural fit if diagnostics are revisited.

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

Volume (integration by parts):

```
int_K h u . grad(phi_h)
```

where `h` and `u` are evaluated at quadrature points from the current DG
solution.

**Key decision: numerical flux for h transport.**

- Upwind/LLF: `F_h = {{h u . n}} - (alpha_h / 2) [[h]]`
  with `alpha_h = max(|u_n^-|, |u_n^+|)`. Dissipative, stable.
- Central: `F_h = {{h u . n}}`. Less diffusive; requires care near shocks or
  thin layers.

Recommended starting point: **LLF upwind**. This is conservative and robust
for the smooth geophysical regime, and it matches the scalar advection split
already used in `A_adv`. For the target benchmarks, this should be the default
unless profiling or conservation checks suggest a simpler central flux is
sufficient.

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

Cell-local vorticity:

```
zeta_K = d_x v_h - d_y u_h   (computed from cell DOFs)
```

Volume term (momentum equation, u-component):

```
-int_K q h v phi_u = -int_K (zeta + f) v phi_u
```

(the `h` cancels: `q * hv = ((zeta+f)/h) * hv = (zeta+f) v`).

**Key decision: how to compute zeta.**

- Option A (local): compute `zeta_K = d_x v - d_y u` directly from the cell
  DOFs at each quadrature point. Simple; no extra solve. May be noisy at
  element boundaries.
- Option B (L2 projection): project `zeta` globally onto the DG space via a
  mass-matrix solve before the residual evaluation. Smoother; adds one solve
  per RK stage.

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

| Decision | Options | Recommended starting point |
|----------|---------|---------------------------|
| Residual structure | method on DGAssembly vs. new class | method on DGAssembly (Option A) |
| Mass flux | LLF upwind vs. central | LLF upwind |
| Bernoulli flux | central vs. central+LLF | central |
| Vorticity `zeta` | local cell vs. L2 projection | local cell |
| PV flux | central vs. central+LLF | central |
| SSP-RK variant | SSP-RK3 vs. SSP-RK4 | SSP-RK3 |
| Aliasing | over-integration vs. split-form | over-integration |
| Entropy stability | none vs. Abgrall correction | none initially |

### 11. Concrete Implementation Order

Use this as the actual coding sequence.

1. Add the missing coefficient-expression primitives from NL-0, starting with
  scalar constants, projection gradients, and coefficient-component access.
2. Implement NL-2 mass residual with a centered or LLF face flux and
  over-integration enabled.
3. Implement NL-3 Bernoulli coupling with the same quadrature and central flux
  strategy.
4. Implement NL-4 PV coupling using local vorticity evaluation first.
5. Keep diagnostics unchanged until the residual path is validated on the
  smooth benchmark set.
6. Add regression tests for each residual block before enabling the full
  nonlinear benchmark loop.
7. Only then consider any optional robustness additions.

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
