# Plan: Background Velocity + Coriolis for the Linear SWE DG Solver

Author: Pedro Peixoto <ppeixoto@usp.br>

Status: **IN PROGRESS -- Steps 1-3 complete, Step 4 next.**

Completed:
- Step 1: CFL fix (`|u_0| + c`) -- done in `swe_main.cpp`.
- Step 2: Background velocity `A_adv` -- assembled and gated on `|u_0|>0`
  in `swe_assembly.hpp`.
- Step 3: Coriolis `C` volume term -- assembled and gated on `|f|>0`
  in `swe_assembly.hpp`.
- IC refactor: split into `ic_depth` / `ic_vel`; benchmarks are pure
  wrappers that set these fields without overriding `equation_set`.
- Benchmarks implemented:
  - `linear_plane_wave` -- combined x+y gravity wave (f=0). T_final=1/c.
  - `linear_inertia_gravity_wave` -- combined x+y Poincare wave (f!=0).
    T_final=2*pi/omega_P. Includes Galilean shift for u0 != 0.
  - `geostrophic_steady_state` -- geostrophic-balance IC; exact = IC
    (steady), Galilean-shifted for u0 != 0. Requires f != 0.
  - `cosine_pulse` -- cosine-bump IC, no exact solution.
  - `linear_adv_h_const_non_div` -- constant h + div-free velocity,
    Galilean-shifted exact solution.

Next: Step 4 -- combined `u_0 != 0` and `f != 0` validation; then Step 5
(`balanced_jet`).

Scope: extend `examples/assembly/shallow_water/` from the current
zero-background, non-rotating linear SWE to:
1. constant non-zero background velocity `(U0, V0)` (adds advection);
2. constant Coriolis parameter `f` (f-plane, adds rotation);
3. a code structure that mirrors the weak form term-by-term;
4. choices that carry over cleanly to nonlinear rotating SWE later.

---

## 1) Target Equations

Linearise the rotating shallow water equations about a uniform base flow of constant
depth `h0`, constant background velocity `u_0 = (U0, V0)`, and constant
Coriolis parameter `f`. Let `U = (h, u, v)^T` be the perturbations. The system
is

$$
\frac{\partial \mathbf{U}}{\partial t}
+ A_x \frac{\partial \mathbf{U}}{\partial x}
+ A_y \frac{\partial \mathbf{U}}{\partial y}
= S\,\mathbf{U},
$$

with flux Jacobians

$$
A_x =
\begin{pmatrix} U_0 & h_0 & 0 \\ g & U_0 & 0 \\ 0 & 0 & U_0 \end{pmatrix},
\qquad
A_y =
\begin{pmatrix} V_0 & 0 & h_0 \\ 0 & V_0 & 0 \\ g & 0 & V_0 \end{pmatrix},
$$

and Coriolis source

$$
S = \begin{pmatrix} 0 & 0 & 0 \\ 0 & 0 & f \\ 0 & -f & 0 \end{pmatrix},
\qquad
S\,\mathbf{U} = (0,\; f v,\; -f u)^T.
$$

The current solver is the special case `U0 = V0 = 0`, `f = 0`.

### Key structural observation

The Jacobians split additively into the **advection** part (the background
velocity) and the **wave** part (the current gravity-wave coupling):

$$
A_x = U_0 I + A_x^{\mathrm{wave}}, \qquad
A_y = V_0 I + A_y^{\mathrm{wave}},
$$

so the normal Jacobian is

$$
A(n) = n_x A_x + n_y A_y = (\mathbf{u}_0\cdot n)\,I + A^{\mathrm{wave}}(n).
$$

Two consequences drive the whole design:

- **Advection is a scalar multiple of the identity.** `(u_0 . n) I` advects
  all three components `h, u, v` with the *same* speed `u_0 . n`. This is
  exactly the scalar upwind advection we already have in
  `examples/assembly/advection/`, applied component-wise.
- **Coriolis has no spatial derivative.** `S` is a zeroth-order (reaction)
  term. It does **not** enter the flux, the Riemann problem, or the
  numerical-flux dissipation at all. It is a volume source only.

---

## 2) Eigenstructure and the Numerical Flux Question

`A^{wave}(n)` has eigenvalues `{+c, -c, 0}` with `c = sqrt(g h0)`. Since
`(u_0 . n) I` commutes with everything, `A(n)` has the **same eigenvectors**
and shifted eigenvalues:

$$
\lambda_{\pm} = \mathbf{u}_0\cdot n \pm c, \qquad
\lambda_0 = \mathbf{u}_0\cdot n.
$$

The exact upwind / Godunov flux for the *combined* operator needs

$$
|A(n)| = R\,\mathrm{diag}\big(|\mathbf{u}_0\cdot n + c|,\;
|\mathbf{u}_0\cdot n - c|,\; |\mathbf{u}_0\cdot n|\big)\,R^{-1}.
$$

This is the crux. There are two ways to build the face flux.

### Option A (DECIDED): operator splitting at the flux level

Treat the wave part and the advection part with separate numerical fluxes and
**add** them:

$$
\mathbf{F}_{\mathrm{num}}
= \underbrace{\tfrac12 A^{\mathrm{wave}}(n)(\mathbf{U}^-+\mathbf{U}^+)
   + \tfrac12 |A^{\mathrm{wave}}(n)|(\mathbf{U}^--\mathbf{U}^+)}
   _{\text{current wave Godunov (unchanged)}}
+ \underbrace{\tfrac12 (\mathbf{u}_0\cdot n)(\mathbf{U}^-+\mathbf{U}^+)
   + \tfrac12 |\mathbf{u}_0\cdot n|(\mathbf{U}^--\mathbf{U}^+)}
   _{\text{scalar upwind advection, applied to each component}}.
$$

Pros:
- Reuses the existing wave Godunov flux **verbatim**.
- The advection flux is the existing scalar upwind, applied to the 3 diagonal
  blocks `(h,h), (u,u), (v,v)` with a shared coefficient -- no new Riemann
  solver.
- Maps to the weak form term-by-term (Section 5).
- Generalises to nonlinear: the advective wave speed and the gravity-wave
  speed are exactly the pieces an HLL/Rusanov solver estimates separately.
- Enables IMEX later (treat fast gravity waves implicitly, slow advection
  explicitly) because the operators stay separate.

Con (accuracy): splitting the dissipation is **not** the exact Riemann
solver, because `|u_0.n +- c| != |u_0.n| + c` in general. For subcritical flow
(`|u_0.n| < c`) the split over-dissipates the upstream-going wave by
`2 |u_0.n|`. This is `O(\mathrm{Mach})` extra dissipation, vanishes as
`u_0 -> 0`, and does **not** affect the formal `O(h^{p+1})` convergence rate
(the flux stays consistent). For the linear benchmarks with small Mach number
this is negligible.

### Option B: exact combined Godunov

Build `|A(n)|` directly from the shifted eigenvalues above. More accurate (true
upwind, minimal dissipation) and still a constant matrix per face in the linear
case. But: the closed form loses the clean block/sparsity pattern of the
current `|A^{wave}(n)|`, needs the eigenvector matrix `R` assembled per face,
and does not carry over to nonlinear as cleanly (where we would switch to an
approximate Riemann solver on the full flux anyway).

**DECISION (confirmed):** use **Option A (splitting)**. It is the most
reusable, the most weak-form-readable, and the most nonlinear/IMEX-ready.
Keep Option B documented as a drop-in alternative for the combined dissipation
if we ever want the sharpest linear results.

---

## 3) Semi-discrete Operator Decomposition

With splitting, the semi-discrete system becomes

$$
M \frac{d\mathbf{U}}{dt}
= \big(A_{\mathrm{wave}} + A_{\mathrm{adv}} + C\big)\,\mathbf{U} + F(t),
$$

where each operator is one physical effect:

| Operator | Origin | Volume term | Face term |
|----------|--------|-------------|-----------|
| `A_wave` | gravity waves | existing 4 couplings | existing central + dissipation |
| `A_adv`  | background velocity | `int_K (u_0.n)`-type advection, x3 diagonal | scalar upwind, x3 diagonal |
| `C`      | Coriolis | `int_K f(v phi_u - u phi_v)` | none |

`A_adv = I_3 (x) A_scalar`: it is three independent copies of the scalar
advection operator (same `u_0` for each field). `C` is a volume-only,
mass-weighted skew coupling of the `u` and `v` blocks.

**Storage (DECIDED):** assemble these as three **separate** PETSc matrices
(`A_wave`, `A_adv`, `C`). The explicit RK4 applies their sum via repeated
`vmultAdd` (no need to materialise a combined `A`). Keeping them separate makes
an IMEX split (wave + Coriolis implicit, advection explicit) possible later
without re-assembly.

---

## 4) Step 1 -- Background Velocity (advection)

### 4.1 Math

Advection part of the flux on a face, per component `w in {h,u,v}`:

$$
\widehat{f}^{\,\mathrm{adv}}(w^-,w^+;n) = (\mathbf{u}_0\cdot n)\,w^{\mathrm{up}}
= \beta^+\, w^- + \beta^-\, w^+,
\quad
\beta^+ = \max(\mathbf{u}_0\cdot n, 0).
$$

This is identical to the scalar advection example, with the constant velocity
`u_0` instead of the variable field. The volume term is `int_K w\, u_0 . grad(phi)`.

### 4.2 Discretisation / code

- **Upwind coefficient `beta^+ = max(u_0.n, 0)` already exists.**
  `assemble::dg::createUpwindFlux<dim>(velocity_func)` in
  `vulpes/assemble/dg_utils.hpp` builds exactly `0.5*(|vel.n| + vel.n)` from a
  velocity callable. We reuse it with a constant `u_0` callable -- no new
  positive-part wrapper needed. (This is what the scalar advection example
  uses; see `examples/assembly/advection/scalar/advection_dg_assembly.hpp`.)
- Volume: `fe::grad_contr_block<k,k>` on each diagonal block with coefficient
  `u_0`, mirroring `wf_cell`.
- Faces: `fe::inner_block<k,k>` diag/neigh with the shared `beta^+`
  coefficient, mirroring `wf_face_diag`/`wf_face_neigh`.
- **Wrappers (decided, see Section 6):** the per-effect weak-form construction
  is wrapped in helper builders so the assembly reads like the math:
  `makeAdvectionForms(u_0, U, V)` returns the advection cell/diag/neigh forms
  (built on `createUpwindFlux` applied to the 3 diagonal blocks).

### 4.3 Fallback to current case

If `U0 == V0 == 0`, `A_adv` is identically zero -- the assembly can skip it,
recovering the current scheme bit-for-bit. Gate on `velocityMagnitude() > 0`.

### 4.4 Benchmark -- advected plane wave (Galilean)

The background-advection part advects all fields uniformly, so by Galilean
invariance: if `W(x,t)` solves the zero-background problem, then
`U(x,t) = W(x - u_0 t, t)` solves the background problem. Proof:

$$
\partial_t U + \mathbf{u}_0\cdot\nabla U + A^{\mathrm{wave}}\nabla U
= \partial_t W + A^{\mathrm{wave}}\nabla W = 0. \checkmark
$$

The existing `linear_plane_wave` benchmark uses a combined x+y IC,
`h(x,y,0) = sin(2pi*x) + sin(2pi*y)`, `u = v = 0`. By linearity the two modes
evolve independently; each is Galilean-shifted by its own background-velocity
component (x-mode by U0, y-mode by V0):

$$
h = \sin\!\big(2\pi(x-U_0 t)\big)\cos(\omega t)
  + \sin\!\big(2\pi(y-V_0 t)\big)\cos(\omega t),
$$
$$
u = -\sqrt{g/h_0}\cos\!\big(2\pi(x-U_0 t)\big)\sin(\omega t),\quad
v = -\sqrt{g/h_0}\cos\!\big(2\pi(y-V_0 t)\big)\sin(\omega t),
$$

with `omega = 2 pi c`. This tests both spatial directions in a single
benchmark. At `T_final = 1/c` both modes complete exactly one period and
return to the IC, so the convergence test is self-consistent.
CFL must use `|u_0| + c` (Section 8).

---

## 5) Step 2 -- Coriolis (f-plane rotation)

### 5.1 Math

Coriolis is the source `S U = (0, f v, -f u)^T`. Its weak form against a test
function `Phi = (phi_h, phi_u, phi_v)` is

$$
\int_K (S\mathbf{U})\cdot\Phi\,dK
= \int_K f\,v\,\phi_u\,dK - \int_K f\,u\,\phi_v\,dK.
$$

So it contributes to two blocks, weighted by the **mass** matrix (no
gradients, no faces):

$$
C:\quad
+f\,\langle v, \phi_u\rangle \;\;(\text{block } (u_{\mathrm{test}},v_{\mathrm{trial}})),
\qquad
-f\,\langle u, \phi_v\rangle \;\;(\text{block } (v_{\mathrm{test}},u_{\mathrm{trial}})).
$$

`C` is skew-symmetric (energy-conserving). As weak forms:

```
+ f * fe::inner_block<u_test, v_trial>(U, V)
- f * fe::inner_block<v_test, u_trial>(U, V)
```

volume only.

### 5.2 Effect on the flux

**None.** Coriolis has no spatial derivative, so the Godunov wave flux and the
upwind advection flux are unchanged. "Godunov + upwind advection" still
applies verbatim; Coriolis is simply added to the volume integral. This
directly answers the question in the task.

### 5.3 Stability / IMEX

Explicit RK4 handles the skew Coriolis term fine while `f * dt << 1`. For fast
rotation (large `f`) an implicit/IMEX treatment is preferable -- another reason
to keep `C` a separate operator (Section 3).

### 5.4 Benchmark -- inertia-gravity (Poincare) wave

With `f != 0` the pure x-plane wave is no longer exact (Coriolis forces `v`
from `u`). Use a single Poincare mode. Seek `U = Re{ \hat U e^{i(kx - omega t)} }`
with `k = (k, 0)`, `k = 2 pi`. Substituting into the linear rotating system:

$$
\hat h = \frac{h_0 k}{\omega}\,\hat u, \qquad
\hat v = -\,i\,\frac{f}{\omega}\,\hat u, \qquad
\boxed{\;\omega^2 = g h_0 k^2 + f^2\;}\quad(\text{Poincare dispersion}).
$$

Taking `\hat u = a` real and real parts (phase `varphi = kx - omega t`):

$$
u = a\cos\varphi, \qquad
h = \frac{h_0 k\,a}{\omega}\cos\varphi, \qquad
v = \frac{f\,a}{\omega}\sin\varphi.
$$

This reduces to the current plane wave when `f -> 0` (`omega -> ck`, `v -> 0`).
Adding background velocity is a Galilean shift of coordinates
`(x, y) -> (x - U0 t, y - V0 t)` (valid because `f` is constant, so `S`
commutes with the shift).

**Exact solution policy (DECIDED): one exact solution per benchmark type.**
Use an exact-solution dispatcher by benchmark, with each benchmark implementing
its own `exactStateAtPoint(pt, t)` branch. The Poincare formula above is used
for plane-wave and inertia-gravity-wave benchmarks; steady benchmarks (for
example `balanced_jet`) use benchmark-specific exact solutions.

Benchmark names:
- `linear_plane_wave` -- combined x+y plane wave (`f=0`, `u_0=0`). Tests both
  spatial directions in one benchmark; replaces the formerly planned separate
  `plane_wave_x` and `plane_wave_y` cases.
- `linear_plane_wave_oblique` -- oblique mode with `(k_x, k_y) != (k, 0)`.
- `linear_inertia_gravity_wave` -- `f != 0`, `u_0 = 0`. Sets
  `coriolis_parameter`; uses the same parameterised exact solution.
- `linear_inertia_gravity_wave_oblique` -- rotating oblique mode for combined
  `U0/V0` advection checks.
- `balanced_jet` -- `f != 0`, steady geostrophic jet, exact solution = IC
  (Section 5.5).
- `unstable_jet` -- balanced jet + Gaussian bumps; qualitative in the linear
  stage, nonlinear validation target later (Section 5.5).
- background velocity supplied via JSON `velocity_x/y` on top of any of these.

### 5.5 Balanced and unstable jet benchmarks (Peixoto & Schreiber 2019)

Reference: P. S. Peixoto and M. Schreiber, *Semi-Lagrangian Exponential
Integration with Application to the Rotating Shallow Water Equations*, SIAM J.
Sci. Comput. 41(5), B903-B928, 2019 (Section 6.3, eqs. 42-44).
[doi:10.1137/18M1206497](https://doi.org/10.1137/18M1206497). This is the
planar (biperiodic) analogue of the Galewsky-Scott-Polvani jet.

Note on variables: the paper uses `U = (u, v, eta)` with `eta` the depth
perturbation about mean depth `eta_bar`. Our code uses `U = (h, u, v)` with `h`
the depth perturbation about `h0`. So paper `eta -> ` our `h`, paper
`eta_bar -> ` our `h0`. Translate on the way in.

**Base jet (eq. 42).** Two opposing zonal jets,

$$
u(x,y) = u_0 \big(\sin(2\pi y / L_y)\big)^{81}, \qquad v(x,y) = 0.
$$

The odd power 81 confines each jet and keeps the sign of `sin`, giving an
eastward jet on `(0, Ly/2)` and a westward jet on `(Ly/2, Ly)`. The opposing
pair makes the zonal momentum integrate to zero over a period, which is what
makes the balanced depth field periodic (below).

**Geostrophic balance (eq. 43).** Choose the depth perturbation so the jet is
an exact steady state:

$$
h_{\mathrm{bal}}(y) = -\frac{f}{g}\int_0^{y} u(x,s)\,ds.
$$

(In our sign convention the `v`-momentum balance `g\,\partial_y h + f u = 0`
gives exactly this.) Since `int_0^{Ly} sin^81 = 0`, `h_bal` is periodic. The
integral has no clean closed form for power 81; compute it once as a 1D profile
in `y` by numerical quadrature (as the paper does) and sample it in the IC.

**Why this is a LINEAR benchmark.** For `u = u(y)`, `v = 0`, `h = h(y)`, every
`x`-derivative vanishes and `div(v) = 0`, so the nonlinear advection `v.grad`
and the nonlinear divergence `-h div(v)` are identically zero. Hence the
balanced jet is an exact steady state of BOTH the nonlinear SWE and our
linearised rotating operator (about rest, `u_0 = 0`, `f != 0`). It exercises
exactly the `C` (Coriolis) coupling plus the wave operator and tests
geostrophic-balance preservation.

- Benchmark `balanced_jet` (`f != 0`, `u_0 = 0`): IC = `(h_bal, u_jet, 0)`.
  Exact solution = IC for all `t` (steady). Error = drift from the initial
  state -- a clean quantitative test of the Coriolis term and balance
  preservation. Fits the current linear plan with no new operator machinery
  (just a new IC + steady exact solution).

**Unstable jet (eq. 44).** Add small Gaussian bumps to the balanced depth to
break the symmetry:

$$
h_p(x,y) = 0.01\,h_0\big[e^{-k\,d_1(x,y)} + e^{-k\,d_2(x,y)}\big],\;
d_i = \frac{(x-x_i)^2}{L_x^2} + \frac{(y-y_i)^2}{L_y^2},
$$

with `k = 1000`, `p_1 = (0.85 L_x, 0.75 L_y)`, `p_2 = (0.15 L_x, 0.25 L_y)`.

- Benchmark `unstable_jet`: IC = balanced jet + `h_p`. The barotropic
  instability and vortex roll-up (paper Figs. 2, 5) are a NONLINEAR phenomenon
  -- they require advection of the perturbation by the jet. In the pure LINEAR
  solver this benchmark only radiates inertia-gravity waves off the bumps while
  the balanced part stays put; it does NOT roll up into vortices. So in the
  linear stage it is qualitative only (no exact solution; reported error zero,
  like a smoke test). It becomes a primary validation target once nonlinear
  advection is in (Section 7), and an intermediate target if we linearise about
  the jet base state (variable-coefficient background, see note below).

**Parameters / nondimensionalisation.** The paper uses Earth-scale dimensional
values: `Lx = Ly = 2*pi*a` (`a = 6371.22 km`), `g = 9.80616`, `f = 2*Omega`
(`Omega = 7.292e-5`), `eta_bar = 10 km` (so `c = sqrt(g*eta_bar) ~ 313 m/s`),
`u0 = 50 m/s`. Our meshes are the unit square `[0,1]^2`, so run a
nondimensional version: keep the jet shape `sin^81(2*pi*y)` (scale-free on
`Ly = 1`) and pick `(g, h0, f, u0)` to set a target Rossby/Froude number, or
add an optional dimensional domain later. `applyBenchmark` sets
`coriolis_parameter` and the jet `u0` (new config field `jet_u0`, or reuse a
generic amplitude).

**Forward-looking link to Step 1 (background velocity).** The *linear stability*
of the jet (its fastest-growing mode) is captured by linearising about the jet
as a spatially-varying base state `u_0 = u(y)` -- i.e. the variable-coefficient
generalisation of Step 1's constant-`u_0` advection. That is a natural
extension once constant background velocity works, and a stepping stone to the
fully nonlinear unstable jet.

---

## 6) Step 3 -- Code Organisation (resemble the weak form)

Each physical effect is one (or a diag/neigh pair of) weak form(s), composed
with `operator+` (the `FeExpressionSum`/`Difference` fix from this branch makes
multi-block accumulation work).

**Wrappers (DECIDED).** Each effect's weak-form construction is wrapped in a
builder so the assembly reads like the math, and so the Godunov flux algebra is
written once. Proposed builders:

- `makeGodunovWaveForms(g, h0, normal, U, V)` -- returns the wave central +
  dissipation diag/neigh forms (the current ~18-line `inner_block` block,
  lifted out of `assembleSystem`). The flux maths `(1/2)A(n)(U^- + U^+) +
  (1/2)|A(n)|(U^- - U^+)` lives inside this one helper.
- `makeAdvectionForms(u_0, normal, U, V)` -- returns the advection cell/diag/
  neigh forms, built on `createUpwindFlux` applied to the 3 diagonal blocks.
- `makeCoriolisForm(f, U, V)` -- returns the volume Coriolis form.

Sketch of the resulting `assembleSystem`:

```
auto [wf_wave_cell, wf_wave_diag, wf_wave_neigh] =
    makeGodunovWaveForms(g, h0, nrm, U, V);          // existing maths, wrapped

if (|u_0| > 0)
  auto [wf_adv_cell, wf_adv_diag, wf_adv_neigh] =
      makeAdvectionForms(u_0, nrm, U, V);            // reuses createUpwindFlux

if (f != 0)
  auto wf_coriolis = makeCoriolisForm(f, U, V);
      // = +f*inner_block<u,v>(U,V) - f*inner_block<v,u>(U,V)
```

**Operators (DECIDED):** assemble into separate matrices `A_wave`, `A_adv`,
`C` (IMEX-ready). The explicit integrator applies their sum via repeated
`vmultAdd` -- no combined `A` is materialised. `A_adv` and `C` are only built
when `|u_0| > 0` and `f != 0` respectively.

**Config (DECIDED):** `ShallowWaterPhysics::Config` gains `coriolis_parameter`
(default 0). `velocity_x/y` already exist. `applyBenchmark` sets
`coriolis_parameter` for the new benchmark.

---

## 7) Step 4 -- Nonlinear Rotating SWE (implementation view)

This section sketches the nonlinear implementation so the linear design choices
above are made with the endgame in mind. It is deliberately issue-focused: the
goal is to surface the hard parts early.

### 7.1 Conservative form and the variable choice

For a DG conservation-law solver the natural form is conservative. With total
depth `h` and momentum `(hu, hv)`,

$$
\mathbf{U} = \begin{pmatrix} h \\ hu \\ hv \end{pmatrix},\quad
F_x = \begin{pmatrix} hu \\ hu^2 + \tfrac12 g h^2 \\ huv \end{pmatrix},\quad
F_y = \begin{pmatrix} hv \\ huv \\ hv^2 + \tfrac12 g h^2 \end{pmatrix},
$$

$$
\partial_t \mathbf{U} + \partial_x F_x + \partial_y F_y = S(\mathbf{U}),
\qquad
S = \begin{pmatrix} 0 \\ f\,hv \\ -f\,hu \end{pmatrix} \;(\text{Coriolis, flat bottom}).
$$

**Issue (variable set).** The linear code uses primitive `(h, u, v)` with `h`
the perturbation; the conservative flux above is cleanest in `(h, hu, hv)` with
`h` total depth. This is a genuine fork, and the literature splits by target
regime (references below).

*Camp 1 -- conservative `(h, hu, hv)` (the DG-SWE mainstream).* Coastal/
hydraulics (Aizinger & Dawson 2002; Kubatko-Westerink DG-SWEM), spherical SWE
(Giraldo-Hesthaven-Warburton 2002; Nair-Thomas-Loft 2005), and the modern
entropy-stable / well-balanced / positivity-preserving line (Gassner-Winters-
Kopriva, GEM 2016; Wintermeyer-Winters-Gassner-Kopriva, JCP 2017 and JCP 2018
wet/dry). Strengths: shocks/hydraulic jumps, mass+momentum conservation,
off-the-shelf Riemann solvers, lake-at-rest well-balancing via hydrostatic
reconstruction. Known weakness: the conservative form does NOT preserve
discrete geostrophic balance or conserve absolute vorticity.

*Camp 2 -- velocity-based / vector-invariant `(u, h)` (the geophysical camp).*
The compatible finite-element dynamical cores (Cotter-Shipton 2012;
Cotter-Thuburn 2014; Thuburn-Cotter 2015; UK Gung-Ho / LFRic / Gusto; Melvin et
al., QJRMS 2019) keep velocity prognostic in vector-invariant form to preserve
steady geostrophic modes, energy/enstrophy, and a C-grid-like discrete vorticity
calculus. This has now crossed into DG: Fu (2022, arXiv:2201.13040) uses
velocity as the unknown -- it is part of the SWE entropy variables -- and still
achieves local conservation, entropy stability, well-balancedness, and
positivity; the vector-invariant spherical DG of arXiv:2303.17120 (2023)
explicitly notes that "all DG methods for the RSWE in the literature discretise
the conservative form and therefore do not conserve absolute vorticity or
preserve linear geostrophic balance," and their vector-invariant DG fixes both
(exact steady discrete geostrophic modes, runs stably with no dissipation).

*Recommendation (revised after the literature review).* For this project's
balanced-flow / rotating regime -- and given that our `balanced_jet` benchmark
(Section 5.5) is precisely a discrete-geostrophic-balance test that the
conservative form is known to fail -- lean toward the **velocity-based /
vector-invariant** formulation. It is also the least-disruptive continuation of
the existing primitive `(h, u, v)` linear core, and recent DG work shows it is
no longer a robustness tradeoff (entropy-stable + well-balanced + positivity are
all achievable). Use conservative `(h, hu, hv)` instead if the priority shifts
to shock-dominated / coastal regimes, where it remains the more standard,
battle-tested choice. Decide before coding the nonlinear core; the two imply
different limiters, Riemann solvers, and well-balancing machinery.

**Decision for this plan:** proceed with the vector-invariant route for
nonlinear development.

**Observation / remark (kept for future reference):** Camp 1 conservative
`(h, hu, hv)` remains a valid fallback path for shock-dominated or coastal
regimes; keep the conservative references and tradeoffs documented for future
branching.

References (variable-set choice).

*Camp 2 -- velocity-based / vector-invariant:*
- Guosheng Fu, *A high-order velocity-based discontinuous Galerkin scheme for
  the shallow water equations* (2022). Takes velocity (part of the SWE entropy
  variables) as the unknown and still attains local conservation, entropy
  stability, well-balancedness, and positivity.
  [arXiv:2201.13040](https://arxiv.org/abs/2201.13040)
- Kieran Ricardo, David Lee, Kenneth Duru, *Conservation and stability in a
  discontinuous Galerkin method for the vector invariant spherical shallow
  water equations* (2023). A vector-invariant DG spectral-element scheme that is
  energy-stable and discretely conserves mass, vorticity, and geostrophic
  balance -- properties the conservative DG form does not have.
  [arXiv:2303.17120](https://arxiv.org/abs/2303.17120)
- Colin J. Cotter, *Compatible finite element methods for geophysical fluid
  dynamics*, Acta Numerica 32 (2023). Review of mimetic/compatible FE that build
  a discrete de Rham complex (a finite-element C-grid analogue) preserving
  steady geostrophic modes.
  [arXiv:2302.13337](https://arxiv.org/abs/2302.13337) /
  [Cambridge Core](https://www.cambridge.org/core/journals/acta-numerica/article/compatible-finite-element-methods-for-geophysical-fluid-dynamics/D2A87A43005D82261B9C7C4BB7CD000E)
- Thomas Melvin, Tommaso Benacchio, Ben Shipway, Nigel Wood, John Thuburn,
  Colin Cotter, *A mixed finite-element, finite-volume, semi-implicit
  discretization for atmospheric dynamics: Cartesian geometry*, QJRMS 145
  (2019). The Met Office Gung-Ho / LFRic dynamical core: vector-invariant,
  mimetic mixed FE/FV with explicit transport.
  [doi:10.1002/qj.3501](https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.3501)

*Camp 1 -- conservative `(h, hu, hv)`, entropy-stable line:*
- Niklas Wintermeyer, Andrew R. Winters, Gregor J. Gassner, David A. Kopriva,
  *An entropy stable nodal DG method for the 2D shallow water equations on
  unstructured curvilinear meshes with discontinuous bathymetry* (JCP 2017).
  Foundational entropy-stable DG-SWE: exactly preserves local mass and momentum
  and satisfies a discrete entropy inequality.
  [arXiv:1509.07096](https://arxiv.org/abs/1509.07096)
- Niklas Wintermeyer, Andrew R. Winters, Gregor J. Gassner, Timothy Warburton,
  *An entropy stable DG method for the shallow water equations on curvilinear
  meshes with wet/dry fronts accelerated by GPUs* (JCP 2018). Adds shock
  capturing and wet/dry positivity to the above, GPU-accelerated.
  [arXiv:1804.02221](https://arxiv.org/abs/1804.02221)
- Hendrik Ranocha, *Shallow water equations: split-form, entropy stable,
  well-balanced, and positivity preserving numerical methods*, GEM 8 (2016). A
  two-parameter family of entropy-conservative fluxes with summation-by-parts
  split-form semidiscretisations and Zhang-Shu positivity.
  [arXiv:1609.08029](https://arxiv.org/abs/1609.08029) /
  [doi:10.1007/s13137-016-0089-9](https://link.springer.com/article/10.1007/s13137-016-0089-9)

### 7.2 What carries over vs what changes

| Aspect | Linear (this plan) | Nonlinear (vector-invariant target) |
|--------|--------------------|-----------|
| Mass matrix `M` | constant, block-diag | unchanged (still L2) |
| Operator | precomputed matrix `A` | state-dependent residual `R(U)`, rebuilt every RK stage |
| Volume term | constant coeffs | split into vector-invariant pieces (mass transport, PV/rotational term, Bernoulli gradient), evaluated at quad points |
| Face flux | central + dissipation (constant `A(n)`, `|A(n)|`) | split numerical fluxes by term (upwind/LLF for mass transport, central plus optional dissipation for PV and Bernoulli couplings) |
| Coriolis `C` | volume source on `(u,v)` | part of PV/rotational coupling in vector-invariant form |
| Cell/face/diag/neigh structure | as built | same assembly skeleton; coefficients become state-dependent |

The biggest structural change: `A` stops being a precomputed matrix. We need a
**residual evaluation** `R(U)` (volume + face) called inside each RK stage.
Keep operator-level separation in the nonlinear code as well: `R_mass`,
`R_rot`, `R_bern`, and (if needed) explicit stabilisation terms.

### 7.3 Numerical flux: vector-invariant path (no direct conservative Rusanov)

Do **not** directly apply conservative-form Rusanov on `(h, hu, hv)` if the
chosen nonlinear formulation is vector-invariant `(h, u, v)`.

$$
\partial_t h + \nabla\cdot(h\mathbf{u}) = 0,
\qquad
\partial_t \mathbf{u} + q\,\mathbf{k}\times(h\mathbf{u}) + \nabla B = 0,
\quad
B = g h + \tfrac12|\mathbf{u}|^2,
\quad
q = (\zeta + f)/h.
$$

Recommended face treatment in this plan:

- Mass equation: scalar upwind / LLF flux for `h` transport with
  `alpha_h = max(|u_n^-|, |u_n^+|)`.
- Bernoulli gradient coupling: central flux as baseline.
- PV/rotational coupling: central flux plus optional LLF-type dissipation with
  a speed based on local normal velocity.

This preserves the linear design philosophy (central plus dissipation, operator
splitting) while staying consistent with the vector-invariant nonlinear choice.
If a conservative nonlinear branch is explored later, conservative Rusanov/HLL
remains available under Camp 1.

### 7.4 Volume term, quadrature and aliasing

`int_K F(U_h):grad(V) dK` must evaluate `F` (quadratic in `U`, plus `h^2`) at
quadrature points. **Issue (aliasing):** under-integration of the nonlinear
flux at high order `p` causes aliasing-driven instability. Mitigations to plan
for: over-integration (consistent quadrature for the polynomial-degree flux),
or split-form / entropy-stable DG (Gassner-Winters-Kopriva) which controls
aliasing by construction. Decide based on target `p`.

### 7.5 Robustness: positivity, shocks, well-balancedness

These are the nonlinear-only hazards with no linear analogue:

- **Positivity (`h > 0`).** Dry/near-dry states break `sqrt(g h)` and the
  primitive reconstruction `u = hu/h`. Need a positivity-preserving limiter
  (Zhang-Shu) and a dry-state-safe velocity reconstruction. Even without true
  wetting/drying, thin layers are a stability risk.
- **Shocks (hydraulic jumps).** Nonlinear SWE forms discontinuities; high-order
  DG produces Gibbs oscillations. Need slope/moment limiting (TVB, minmod) or
  artificial viscosity / WENO. This is a substantial new component absent in the
  linear solver.
- **Well-balancedness.** Naive DG does not preserve steady states discretely.
  The `balanced_jet` (Section 5.5) is the litmus test: a non-well-balanced
  scheme spuriously generates motion from the geostrophically balanced jet.
  Lake-at-rest well-balancing (hydrostatic reconstruction) is standard;
  **geostrophic** (rotating) well-balancing is harder and an active research
  area -- flag as a known risk, not a day-one requirement.

### 7.6 Time integration

- **Explicit:** SSP-RK (strong-stability-preserving) is preferred over plain
  RK4 once limiters/shocks are involved. CFL uses the spatially varying
  `max(|u| + sqrt(g h))`, so `dt` becomes adaptive.
- **IMEX / exponential (the paper's regime).** For atmosphere/ocean scales the
  gravity waves are stiff relative to advection. The separate-operator design
  (`A_wave + C` linear-stiff, advection nonlinear-nonstiff) is exactly the
  spatial-discretisation split that enables a semi-implicit, IMEX, or
  exponential treatment of the linear part while advecting explicitly. This is
  the bridge to Peixoto & Schreiber (2019): `exp(dt (A_wave + C))` on the
  stiff linear part, semi-Lagrangian/explicit on advection. Keeping the
  operators separate (Section 3) is what makes this reachable without re-work.

### 7.7 Coriolis and conservation diagnostics

In the vector-invariant path, Coriolis is carried inside the PV/rotational
coupling (`q = (\zeta + f)/h`) and remains a lower-order source-like effect
with no separate Riemann solve. (Camp 1 conservative form uses
`S = (0, f\,hv, -f\,hu)`.) On a beta-plane `f = f_0 + beta\,y` it becomes a
spatially varying coefficient.
Long runs (climate-like, cf. the paper's energy spectra) motivate
energy-conserving or entropy-stable DG; track total mass, energy, and potential
enstrophy as diagnostics.

### 7.8 Consolidated risk list (for discussion)

1. Variable set and branch scope: keep vector-invariant as the active path;
  conservative Camp 1 remains a documented fallback.
2. Residual rebuild every RK stage: performance and code restructure (7.2).
3. Riemann solver choice and robustness near dry states (7.3, 7.5).
4. Aliasing at high `p`: over-integration vs split-form (7.4).
5. Limiting strategy for shocks; interaction with positivity (7.5).
6. Well-balancedness, especially geostrophic balance (7.5) -- `balanced_jet`
   is the test; full rotating well-balancing may be out of initial scope.
7. Adaptive CFL and (later) IMEX/exponential time stepping (7.6).

---

## 8) CFL Update (needed for Step 1)

Max signal speed on a face is `|u_0.n| + c`, so the stable step uses

$$
\Delta t = \mathrm{CFL}\cdot\frac{h_{\min}}{(2p+1)\,(|\mathbf{u}_0| + c)}.
$$

Current `swe_main` uses `max(velocityMagnitude, waveSpeed)`. This must become
`velocityMagnitude + waveSpeed` once background velocity is active. (Bug-ish
today, but harmless while `u_0 = 0`.)

---

## 9) Decisions

All design questions are settled.

1. **Flux:** operator splitting (**Option A**) -- wave Godunov + scalar upwind
   advection. Not the exact combined Godunov.
2. **Operators:** stored as **separate** matrices (`A_wave`, `A_adv`, `C`);
   the explicit integrator sums them via `vmultAdd`. IMEX-ready.
3. **Upwind coefficient:** reuse `assemble::dg::createUpwindFlux<dim>` (already
   builds `0.5*(|vel.n| + vel.n) = max(vel.n, 0)`); no new positive-part
   wrapper.
4. **Wrappers:** add per-effect builders -- `makeGodunovWaveForms`,
   `makeAdvectionForms`, `makeCoriolisForm` -- so the assembly reads like the
   maths and the Godunov flux algebra is written once (Section 6).
5. **Exact solution policy:** one exact solution per benchmark type via a
  benchmark dispatcher; wave benchmarks use parameterised plane/Poincare
  formulas (with Galilean shift), steady benchmarks keep benchmark-specific
  exact solutions (for example `balanced_jet`: exact = IC).
6. **Config field name:** `coriolis_parameter` (default 0).

---

## 10) Proposed Implementation Order and Validation Ladder

1. ~~CFL fix (`|u_0| + c`)~~ **DONE.**
2. ~~Background velocity: `A_adv` assembly (gated on `|u_0|>0`), advected
  combined x+y plane-wave exact solution (Section 4.4).~~ **DONE.**
3. Coriolis: `C` volume term (gated on `f != 0`), `linear_inertia_gravity_wave`
   benchmark (Poincare wave exact solution). `coriolis_parameter` added to
   Config/JSON. **NEXT: assemble `C` in `swe_assembly.hpp`.**
   **Validate:** `O(h^{p+1})` on the inertia-gravity wave; `f=0` reproduces
   Step 2.
4. Combined `u_0 != 0` and `f != 0`: advected oblique Poincare wave.
  **Validate:** convergence with the Galilean-shifted exact solution in both
  velocity components.
5. `balanced_jet` benchmark (Section 5.5): geostrophically balanced jet IC,
   steady exact solution. **Validate:** the state stays steady (drift -> 0
   under refinement); requires `f != 0`, no new operators. Add `unstable_jet`
   IC as a qualitative smoke test (gravity-wave radiation only in the linear
   stage).
6. Keep the separate-operator design (`A_wave`, `A_adv`, `C`) throughout and
  add a nonlinear residual abstraction with term-wise fluxes (`R_mass`,
  `R_rot`, `R_bern`). Confirm no change in linear results before nonlinear
  extension.

---

## 11) Related DG / RSWE literature (curated)

Curated from the related-work survey of Ricardo, Lee & Duru (2023,
arXiv:2303.17120) plus the verifications below. Grouped by how useful each is to
this project; each entry has a one-line description and a usefulness verdict.

### Most useful -- DG-RSWE foundations and the variable-set question

- F. X. Giraldo, J. S. Hesthaven, T. Warburton, *Nodal high-order discontinuous
  Galerkin methods for the spherical shallow water equations*, JCP 181 (2002).
  First DG method for the RSWE; conservative form on an icosahedral grid in
  Cartesian coordinates with a Lagrange multiplier constraining flow to the
  sphere. **Useful:** the origin of DG-RSWE; the conservative-form baseline our
  Section 7.1 weighs against.
  [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0021999102971391)
- R. D. Nair, S. J. Thomas, R. D. Loft, *A discontinuous Galerkin global shallow
  water model*, Monthly Weather Review 133, 876-888 (2005). First cubed-sphere
  DG-RSWE, conservative form. **Useful:** second foundational DG-RSWE reference.
  [doi:10.1175/MWR2903.1](https://journals.ametsoc.org/view/journals/mwre/133/4/mwr2903.1.xml)
- G. J. Gassner, A. R. Winters, D. A. Kopriva, *A well balanced and entropy
  conservative discontinuous Galerkin spectral element method for the shallow
  water equations*, Applied Mathematics and Computation 272, 291-308 (2016).
  Energy/entropy-conserving split-form DG-SEM for the (non-rotating) 1D SWE via
  a skew-symmetric formulation and a special entropy-conservative interface
  flux. **Useful:** the split-form entropy-stable DG-SWE foundation (distinct
  from Ranocha's GEM 2016 SBP paper cited in 7.1).
  [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0096300315009261)
- M. A. Taylor, A. Fournier, *A compatible and conservative spectral element
  method on unstructured grids*, JCP 229 (2010). Compatible (vector-invariant)
  CG-SEM that locally conserves mass, energy, and potential vorticity *without*
  conservative form. **Useful:** concrete evidence that the vector-invariant
  route buys the conservation/balance properties the conservative form lacks --
  the Camp 2 argument in Section 7.1.
  [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0021999110001841)

### Entropy-stability machinery (Section 7.4 / 7.5 shock + aliasing control)

- R. Abgrall, *A general framework to construct schemes satisfying additional
  conservation relations ...*, JCP 372 (2018). Entropy-correction-term framework
  for residual-distribution / DG / flux-reconstruction schemes -- an alternative
  to split-form for entropy stability. **Useful:** a route to entropy stability
  that may be lighter to add to our existing DG than full split-form SBP.
  [arXiv:1711.10358](https://arxiv.org/abs/1711.10358)
- R. Abgrall et al., *Reinterpretation and extension of entropy correction terms
  for residual distribution and discontinuous Galerkin schemes* (2022).
  Extends the above to structure-preserving DG. **Useful:** same line, applied
  to DG specifically.
  [arXiv:1908.04556](https://arxiv.org/abs/1908.04556)
- E. Gaburro, P. Offner, M. Ricchiuto, D. Torlo, *High order entropy preserving
  ADER-DG schemes*, Applied Mathematics and Computation 440, 127644 (2023).
  Equips ADER-DG with entropy correction terms that balance entropy production
  in space (after Abgrall). **Useful:** generic entropy-preserving recipe that
  would apply to the rotating SWE flux.
  [doi:10.1016/j.amc.2022.127644](https://doi.org/10.1016/j.amc.2022.127644)

### Staggered / semi-implicit DG (Section 7.6 IMEX, C-grid-like layouts)

- M. Dumbser, V. Casulli, *A staggered semi-implicit spectral discontinuous
  Galerkin scheme for the shallow water equations*, Applied Mathematics and
  Computation 219 (2013). Free-surface on the main grid, momentum on staggered
  dual cells; pressure implicit, convection explicit. **Useful:** a DG analogue
  of the C-grid semi-implicit split -- a concrete template for our IMEX
  forward-look (fast gravity waves implicit, advection explicit).
  [AMC](https://dl.acm.org/doi/abs/10.1016/j.amc.2013.02.041)

### CG-SEM dispersion / filtering drawbacks (motivation for entropy-stable DG)

- T. Melvin et al., *Dispersion analysis of the spectral element method*, QJRMS
  138 (2012). Documents why collocated SEM needs filtering / artificial
  viscosity. **Useful (as motivation):** supports the choice of entropy-stable
  DG fluxes over ad-hoc filtering (Section 7.4).
  [doi:10.1002/qj.1906](https://rmets.onlinelibrary.wiley.com/doi/10.1002/qj.1906)
- J. M. Dennis, J. Edwards, K. J. Evans, O. Guba, P. H. Lauritzen, A. A. Mirin,
  A. St-Cyr, M. A. Taylor, P. H. Worley, *CAM-SE: A scalable spectral element
  dynamical core for the Community Atmosphere Model*, Int. J. High Perform.
  Comput. Appl. 26, 74-89 (2012). **Useful (as motivation):** same filtering
  point in a production-scale SEM core; lower priority for our DG design.
  [doi:10.1177/1094342011428142](https://journals.sagepub.com/doi/abs/10.1177/1094342011428142)
- P. Ullrich et al. (2018), SEM dynamical-core dispersion/filtering. **Note:**
  the exact 2018 reference could not be confirmed (several Ullrich dynamical-
  core / DCMIP papers from that period); verify against the citation in
  arXiv:2303.17120 before using.

### Well-balanced FV without rotation (Section 7.5 background; lower priority)

- M. J. Castro et al., *Well-balanced methods for the shallow water equations in
  spherical coordinates*, Computers & Fluids (2017) and the 2008 companion
  finite-volume work. Accurately maintain steady states, aimed at tsunami
  simulation where Coriolis is negligible. **Less aligned:** our focus is
  rotating/geostrophic balance, so these inform well-balancing ideas
  (Section 7.5) but are not a direct template.
  [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0045793017303237)

Net read for us: the DG-RSWE foundations (Giraldo 2002, Nair 2005) plus the
energy/entropy-stable split-form line (Gassner 2016, Wintermeyer 2017) define
the conservative baseline; Taylor-Fournier 2010 and the vector-invariant DG of
arXiv:2303.17120 are the strongest evidence for the velocity-based/
vector-invariant choice favoured in Section 7.1; Abgrall's entropy-correction
framework and Dumbser-Casulli's staggered semi-implicit DG are the most
directly reusable techniques for, respectively, entropy stability and the IMEX
time-stepping forward-look.

---

## 12) Recommendation for the vulpes polyDG implementation

A key constraint shapes everything below: **vulpes is a polytopal (Voronoi)
modal-DG framework.** Most of the entropy-stable SWE literature
(Gassner 2016, Wintermeyer 2017, and the split-form DG-SEM line) is built on
**tensor-product Gauss-Lobatto SBP operators on quadrilaterals**, which do not
exist on general polygons. So the off-the-shelf split-form entropy-stable
machinery is *not* directly portable to our meshes. The recommendation works
within what modal polytopal DG actually supports.

### 12.1 Headline

Build the rotating SWE solver as a **modal discontinuous Galerkin scheme on the
existing polytopal mesh**, in **velocity-based / vector-invariant** variables
`(h, u, v)`, with a **term-wise vector-invariant numerical flux** for the
nonlinear stage, **explicit SSP-RK time stepping with the operators kept
separate** (wave + advection + Coriolis), and robustness added incrementally
(over-integration, then positivity, then -- only if needed -- limiting or
Abgrall-style entropy correction). Keep the option to switch to conservative
`(h, hu, hv)` if the target ever moves to shock-dominated / coastal regimes.

### 12.2 Spatial discretization and variables

- **Stay modal polytopal DG** (Voronoi cells, orthogonal modal Legendre basis):
  it is what vulpes has, it is the natural polytopal-DG choice
  (Cangiani-Dong-Georgoulis-Houston style), and the linear solver already runs
  on it.
- **Linear steps (1-3 of Section 10): keep primitive `(h, u, v)`.** No reason
  to change; the balanced-jet test passes because the linear operator preserves
  the geostrophic steady state exactly.
- **Nonlinear extension: go vector-invariant / velocity-based**, per Section 7.1.
  Rationale recap: our regime is rotating *balanced* flow, the `balanced_jet`
  benchmark is exactly the discrete-geostrophic-balance test the conservative
  form is known to fail (arXiv:2303.17120), velocity is part of the SWE entropy
  variables (Fu 2022), and it is the least-disruptive continuation of the
  primitive linear core. **Switch to conservative `(h, hu, hv)` only if** the
  use-case shifts to hydraulic jumps / coastal / tsunami, where the conservative
  form plus standard Riemann solvers and lake-at-rest well-balancing is the more
  battle-tested choice.

### 12.3 Numerical flux

- **Linear:** the decided central + dissipation (exact upwind for the linear
  system), split into wave Godunov + scalar upwind advection (Section 2,
  Option A).
- **Nonlinear (active vector-invariant path):** use term-wise fluxes consistent
  with Section 7.3: upwind/LLF for mass transport, central flux for Bernoulli
  coupling, and central plus optional LLF-type stabilization for PV/rotational
  coupling.
- **Observation / remark (Camp 1 fallback):** if a conservative `(h, hu, hv)`
  branch is activated later, conservative Rusanov/HLL/HLLC remains the standard
  fallback choice for that branch.

### 12.4 Stabilisation and robustness (the polytopal-specific part)

Because split-form DG-SEM is off the table on polygons, add robustness in this
order, stopping as soon as the target regime is stable:

1. **Over-integration** of the nonlinear (quadratic, plus `h^2`) flux --
   consistent quadrature for the polynomial-degree integrand -- to control
   aliasing at high `p`. Cheapest first line of defence.
2. **Positivity limiter (Zhang-Shu)** for `h > 0`: a cell-average scaling
   limiter that works on general cells (no tensor-product requirement). Needed
   before any near-dry state.
3. **Entropy stability, only if required:** use **Abgrall-style entropy
   correction terms** (arXiv:1711.10358; Gaburro 2023) rather than split-form
   SBP -- this is the entropy-stability route compatible with modal polytopal
   DG.
4. **Shock limiting** (slope/moment or artificial viscosity) only if the regime
   develops hydraulic jumps; for the smooth balanced/geophysical benchmarks it
   can be deferred.

### 12.5 Time integration

- **Explicit SSP-RK** (replacing plain RK4 once limiters are in), with the
  spatially varying CFL `dt ~ h_min / ((2p+1)(|u| + sqrt(g h)))`.
- **Keep `A_wave`, `A_adv`, `C` as separate operators** (Section 3). This is the
  enabler for the IMEX / exponential direction of Peixoto & Schreiber (2019):
  treat the stiff linear wave+Coriolis part implicitly/exponentially and advect
  explicitly. Dumbser-Casulli (2013) is the closest DG template for the
  semi-implicit variant.

### 12.6 Well-balancedness

The `balanced_jet` is the diagnostic. The linear solver preserves it by
construction; for the nonlinear solver, full *geostrophic* well-balancing is
research-grade and **not** a day-one requirement -- use the jet to measure
spurious drift, and rely on the vector-invariant form to at least preserve
*linear* geostrophic balance.

### 12.7 One-line summary

Modal polytopal DG, vector-invariant `(h, u, v)`, term-wise vector-invariant
fluxes, explicit SSP-RK with separated wave/advection/Coriolis operators;
over-integration + Zhang-Shu positivity for robustness, Abgrall entropy
correction only if needed; keep conservative `(h, hu, hv)` in reserve for
shock/coastal regimes.

### 12.8 Adopting Ricardo-Lee-Duru in vulpes (decided: Option A)

Ricardo, Lee & Duru (2023, arXiv:2303.17120) is the reference whose
vector-invariant, conservation-oriented philosophy this plan follows. We adopt
its *formulation and numerical flux* but NOT its exact-conservation
discretisation, for a concrete structural reason recorded here for future work.

**What their method rests on.** Their discrete conservation of absolute
vorticity and energy is *derived from* an element-local summation-by-parts (SBP)
identity, `<grad_d phi, w> + <phi, div_d w> = <phi w, n>_dOmega`. That SBP
property exists only because of three coupled choices: (i) quadrilateral
tensor-product elements (reference `[-1,1]^2`, `d/dxi`, `d/deta`); (ii) a nodal
Gauss-Lobatto-Legendre basis with collocated GLL quadrature, giving a DIAGONAL
(lumped) mass matrix; (iii) discrete div/grad/curl from covariant/contravariant
basis vectors on that tensor-product reference. Mass conservation is flux
telescoping; vorticity and energy conservation are SBP consequences; their flux
(`Ghat = {{G}} + alpha[[F]].n`, `Fhat = {{F}} + beta[[G]]`, with `alpha=beta=0`
energy-conserving and `alpha>0` Rusanov-type entropy-stable) closes the proofs.

**Why the exact-conservation part does not port.** vulpes is MODAL DG on
POLYTOPAL (Voronoi) cells with mass matrices formed by quadrature over a
simplexified polygon -- it has none of (i)-(iii): no tensor-product reference,
no GLL collocation / diagonal mass, no SBP operators. This is the same obstacle
noted for split-form DG-SEM in Section 12 intro; Ricardo-Lee-Duru is in that
same SBP/GLL family. So the vorticity/energy conservation theorems do not carry
over to our meshes.

**What we adopt (Option A).**
- The **vector-invariant formulation** and variables -- maps cleanly onto the
  vulpes FE-expression machinery (`inner_block`, `grad_contr_block`, etc.).
- Their **single broken DG spaces** for `(h, u)` -- matches vulpes (no
  staggering, no H(div)).
- Their **numerical-flux design** with the `alpha`/`beta` parametrisation --
  mesh-agnostic; use `alpha>0` (LLF-type stabilization) for entropy stability.
- We **re-derive** div/grad/curl from modal quadrature instead of tensor-product
  `d/dxi, d/deta`.

**What we give up, and the fallback.** We do NOT get exact discrete energy /
absolute-vorticity conservation (those need the SBP/GLL structure). We accept
this and use `balanced_jet` to measure spurious drift. **Fallback (Option B), if
exact conservation later becomes essential:** add a nodal GLL tensor-product
FE space + collocated (lumped) quadrature + SBP operators to vulpes and run the
faithful Ricardo-Lee-Duru scheme on the `rectangle_periodic_quad` meshes -- a
bounded but real development that abandons polytopal generality on those runs.
(Option C -- SBP-type operators on general polygons -- is open research and out
of scope.)

Reference: K. Ricardo, D. Lee, K. Duru, *Conservation and stability in a
discontinuous Galerkin method for the vector invariant spherical shallow water
equations* (2023).
[arXiv:2303.17120](https://arxiv.org/abs/2303.17120)
