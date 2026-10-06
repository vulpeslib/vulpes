# Shallow Water Equations on Polytopal DG Meshes

Author: Pedro Peixoto <ppeixoto@usp.br>

---

## Part I: Linear Rotating SWE

---

### 1. Governing Equations

We solve the linearized rotating SWE about a rest state of uniform depth $h_0$,
constant background velocity $\mathbf{U}_0 = (u_0, v_0)$, and constant Coriolis
parameter $f$ (f-plane). The prognostic state is $\mathbf{U} = (h, u, v)^\top$:

$$\frac{\partial \mathbf{U}}{\partial t} + A_x \frac{\partial \mathbf{U}}{\partial x} + A_y \frac{\partial \mathbf{U}}{\partial y} = S\mathbf{U},$$

with flux Jacobians

$$A_x = \begin{pmatrix} u_0 & h_0 & 0 \\ g & u_0 & 0 \\ 0 & 0 & u_0 \end{pmatrix}, \qquad A_y = \begin{pmatrix} v_0 & 0 & h_0 \\ 0 & v_0 & 0 \\ g & 0 & v_0 \end{pmatrix},$$

and Coriolis source $S\mathbf{U} = (0,\; fv,\; -fu)^\top$. Setting $u_0 = v_0 = 0$,
$f = 0$ recovers the gravity-wave-only system.

#### Additive Splitting

$$A_x = u_0 I + A_x^{\text{wave}}, \qquad A_y = v_0 I + A_y^{\text{wave}}.$$

The normal Jacobian on a face with outward normal $n = (n_x, n_y)$:

$$A(n) = (\mathbf{U}_0 \cdot n)\,I + A^{\text{wave}}(n).$$

Two consequences drive the design:
- Advection $(\mathbf{U}_0 \cdot n)I$ advects all three components at the same
  speed — scalar upwind applied component-wise.
- Coriolis has no spatial derivative and enters only as a volume source.

---

### 2. Operator Decomposition

Semi-discrete system:

$$M\frac{d\mathbf{U}}{dt} = \bigl(A^{\text{wave}} + A^{\text{adv}} + C\bigr)\,\mathbf{U}.$$

| Operator | Physics | Volume term | Face term |
|----------|---------|-------------|-----------|
| $A^{\text{wave}}$ | Gravity waves | $\int_K A^{\text{wave}}(\nabla)\mathbf{U}\cdot\mathbf{V}$ | Godunov: central + dissipation |
| $A^{\text{adv}}$ | Background velocity | $\int_K(\mathbf{U}_0\cdot\nabla\phi)\,w$ (×3 diagonal) | Scalar upwind (×3 diagonal) |
| $C$ | Coriolis | $+f\langle v,\phi_u\rangle - f\langle u,\phi_v\rangle$ | None |

---

### 3. DG Weak Forms

Let $\phi$ be a scalar DG test function on cell $K$.

#### 3.1 Gravity-Wave Operator $A^{\text{wave}}$

Volume (integration by parts on the flux divergence), **`wf_vol`**:

$$
-\int_K \bigl[h_0(u\,\partial_x\phi + v\,\partial_y\phi) + g\,h\,\partial_x\phi_u + g\,h\,\partial_y\phi_v\bigr]\,dK.
$$

Face (Godunov: central + upwind dissipation):

$$\hat{F}^{\text{wave}}(n) = \tfrac{1}{2}A^{\text{wave}}(n)(\mathbf{U}^- + \mathbf{U}^+) + \tfrac{1}{2}\lvert A^{\text{wave}}(n)\rvert(\mathbf{U}^- - \mathbf{U}^+),$$

where $\lvert A^{\text{wave}}(n)\rvert$ uses eigenvalues $\pm c$, $0$ with $c = \sqrt{gh_0}$.

#### 3.2 Advection Operator $A^{\text{adv}}$ (active when $|\mathbf{U}_0| > 0$)

Scalar upwind flux for component $w$:

$$\hat{F}^{\text{adv}}(w^-, w^+; n) = \beta^+ w^- + \beta^- w^+, \qquad \beta^\pm = \tfrac{1}{2}(\mathbf{U}_0\cdot n \pm |\mathbf{U}_0\cdot n|).$$

Volume, **`wf_adv`**:

$$
\int_K w\,(\mathbf{U}_0 \cdot \nabla\phi)\,dK \quad [w \in \{h, u, v\}].
$$

#### 3.3 Coriolis Operator $C$ (active when $f \neq 0$)

Volume only, skew-symmetric (energy-conserving), **`wf_coriolis`**:

$$
+f\int_K v\,\phi_u\,dK \;-\; f\int_K u\,\phi_v\,dK.
$$

---

### 4. Benchmarks (Linear SWE)

All benchmarks run on the periodic unit square $[0,1]^2$ with `equation_set = linear_swe`.

#### `linear_plane_wave`

Combined $x$+$y$ gravity wave, $f = 0$. IC: $h = \sin(2\pi n x) + \sin(2\pi n y)$, $u = v = 0$,
wave mode number $n$ = `wave_mode` (integer, default $1$).
Exact solution at time $t$ (Galilean-shifted by $\mathbf{U}_0$):

$$h = \bigl[\sin(2\pi n(x-u_0 t)) + \sin(2\pi n(y-v_0 t))\bigr]\cos(\omega t), \qquad \omega = kc,\; k = 2\pi n,\; c = \sqrt{gh_0}.$$

$T_{\text{final}} = 1/c$ (one period). Tests the wave operator and Galilean shift from $A^{\text{adv}}$.

#### `linear_inertia_gravity_wave`

Poincaré (inertia-gravity) wave, $f \neq 0$.
Dispersion relation: $\omega_P^2 = gh_0 k^2 + f^2$, $k = 2\pi n$, wave mode number $n$ =
`wave_mode` (integer, default $1$).
Sum of $x$-mode and $y$-mode waves. Exact solution ($x$-mode, phase $\varphi_x = k(x-u_0 t) - \omega_P t$):

$$h_x = \frac{h_0 k}{\omega_P}\cos\varphi_x, \qquad u_x = \cos\varphi_x, \qquad v_x = \frac{f}{\omega_P}\sin\varphi_x.$$

$T_{\text{final}} = 2\pi/\omega_P$ (one Poincaré period). Tests the Coriolis operator $C$.

#### `linear_geostrophic_balance`

Geostrophically balanced 2D vortex; exact solution = IC (steady for `linear_swe` only).
Stream function $\psi = \frac{1}{2\pi}\cos(2\pi x)\cos(2\pi y)$:

$$h = h_0 - \frac{f}{g\cdot 2\pi}\cos(2\pi x)\cos(2\pi y), \qquad u = -\cos(2\pi x)\sin(2\pi y), \qquad v = \sin(2\pi x)\cos(2\pi y).$$

The 2D velocity field has an $O(|\mathbf{u}|^2)$ imbalance in the nonlinear momentum equation,
so this benchmark is not steady under `nonlinear_swe`. Galilean-shifted when $u_0 \neq 0$.
Requires $f \neq 0$.

#### `zonal_geostrophic_balance`

Purely zonal flow: $u = U_0\sin(2\pi y)$, $v = 0$, with

$$h = h_0 + \frac{fU_0}{g\cdot 2\pi}\cos(2\pi y).$$

For zonal flows the nonlinear momentum equation reduces to $fu + g\,\partial_y h = 0$ (the
$u\,\partial_y u$ contributions from the vorticity term and the KE gradient cancel exactly),
making this an **exact steady state for both linear and nonlinear SWE**. Uses `jet_u0` for
$U_0$. Requires $f \neq 0$.

#### `balanced_jet`

Geostrophically balanced zonal jet (Peixoto & Schreiber 2019, sec. 6.3); exact solution = IC (steady).

$$u(y) = U_0\sin^{81}(2\pi y), \qquad v = 0, \qquad h_{\text{bal}}(y) = h_0 - \frac{f}{g}\int_0^y u(s)\,ds.$$

The integral is computed by trapezoidal quadrature on a 2000-point grid. By the same
argument as `zonal_geostrophic_balance`, this is also exact for nonlinear SWE.
Nondimensional parameters matching Peixoto & Schreiber: $g=1$, $h_0=1$, $f=4$, $U_0=0.1$.

#### `linear_adv_h_const_non_div`

Constant depth, divergence-free velocity IC. Pure scalar advection exact solution
(Galilean shift). Tests $A^{\text{adv}}$ in isolation.

#### `cosine_pulse`

Cosine-bump depth IC; no exact solution. Qualitative smoke test for wave dispersion.

---

### 5. Implementation Notes

- Assembly lives in `swe_assembly.hpp`. The three operators are assembled as separate
  matrices and summed in the RK4 integrator.
- $A^{\text{adv}}$ is assembled only when $|\mathbf{U}_0| > 0$; $C$ only when $f \neq 0$.
- CFL uses $|\mathbf{U}_0| + c$ (correct bound for the Godunov + upwind splitting).
- Mass matrix is block-diagonal: $I_3 \otimes M_{\text{scalar}}$. Scalar LU factorisation
  for L2 projections.
- L2 error is measured both matrix-based (assembled mass matrix) and
  integration-based (direct Gauss quadrature).

#### Integration back-end policy (`integration_type`)

The JSON parameter `"integration_type"` selects the quadrature strategy used when
assembling the linear operators. Both values produce bit-identical results:

| Value | Behavior |
|-------|-----------|
| `simplexify_only` (default) | Gauss quadrature on simplex sub-triangulation for every form. |
| `qfree_simplexify` | Quadrature-free (exact polynomial) integration for all polynomial forms; simplexify for the advection face term (upwind flux is not a polynomial). |

#### Scalar per-block test/trial functions

All linear block forms are expressed using scalar per-block test and trial functions:
`TestFunction<FS,k,k+1>` (denoted $V_k$) and `TrialFunction<FS,l,l+1>` (denoted $U_l$).

Both the simplexify integrator (compile-time block routing via `evaluate<J,I>`) and
the qfree integrator (runtime routing via `evaluatePoly(bi,bj)`) handle these the
same way: the expression returns zero for inactive $(k,l)$ pairs and the scalar
polynomial for the active pair. The same C++ expression object is therefore used for
both integrator back-ends with no duplication.

**Re-expression rules used in the code** (replacing `grad_contr_block` and `inner_block`,
which have no polynomial path):

- `inner_block(c, U, V)` at block $(k,l)$ $\;\longrightarrow\;$ `c * V_k * U_l`
- `grad_contr_block(A, grad(V), U)` at block $(k,l)$ $\;\longrightarrow\;$ `inner(A, grad(V_k)) * U_l`

#### Coefficient vectors via `make_vec`

Constant coefficient vectors (e.g. $[h_0, 0]$, $[g, 0]$, $[U_0, V_0]$) are encoded as

```cpp
auto cx_h0 = fe::make_vec(c_h0, c_0);  // [h0, 0]
```

`FeExpressionMakeVec` exposes `evaluatePoly` by stacking each component's 1-row
polynomial matrix into an $N$-row result (row $k$ = spatial component $k$), so
`inner(make_vec(...), grad(phi))` is qfree-admissible without any extra projection.

#### Face normals

Face normal components $n_x$, $n_y$ are extracted as

```cpp
auto nx = fe::inner(nrm, fe::make_vec(c_1, c_0));  // n . e_x
auto ny = fe::inner(nrm, fe::make_vec(c_0, c_1));  // n . e_y
```

Both operands have void `evaluatePoly` (pure coefficients), so `FeExpressionInner`
uses its both-void branch: `evaluatePoly` returns `void()`, and `evaluatePolyCoef`
computes the scalar dot product, giving a $1\times 1$ coefficient as expected.

---

## Part II: Nonlinear Rotating SWE

---

### 6. Governing Equations

The nonlinear rotating SWE in **vector-invariant form**, state $(h, u, v)$:

$$\partial_t h + \nabla\cdot(h\mathbf{u}) = 0,$$

$$\partial_t u - (\zeta + f)v + \partial_x B = 0,$$

$$\partial_t v + (\zeta + f)u + \partial_y B = 0,$$

where $h$ is the total fluid depth (not a perturbation), $\mathbf{u} = (u,v)$, and

$$B = gh + \tfrac{1}{2}(u^2+v^2) \quad\text{(Bernoulli)}, \qquad \zeta = \partial_x v - \partial_y u \quad\text{(relative vorticity)}, \qquad q = \frac{\zeta+f}{h} \quad\text{(PV)}.$$

**Why vector-invariant?** The conservative form $(h, hu, hv)$ does not discretely
preserve geostrophic balance (Ricardo, Lee & Duru 2023). The velocity-based
vector-invariant form is the standard choice in geophysical dynamical cores and
the natural nonlinear extension of the linear solver variables.

**Relation to the linear solver.** At small amplitude about a rest state
($h = h_0 + h'$, small $\mathbf{u}$):
- $(\zeta + f)v \approx fv$ — Coriolis coupling in $C$;
- $\partial_x B \approx g\,\partial_x h'$ — pressure gradient in $A^{\text{wave}}$;
- $\nabla\cdot(h\mathbf{u}) \approx h_0\,\nabla\cdot\mathbf{u}$ — divergence coupling in $A^{\text{wave}}$.

---

### 7. What Carries Over from the Linear Solver

| Aspect | Linear solver | Nonlinear solver |
|--------|--------------|-----------------|
| State | $(h', u, v)$ — perturbation depth | $(h, u, v)$ — total depth |
| Mesh / FE space | polytopal modal DG, order $p$ | unchanged |
| Mass matrix $M$ | $I_3 \otimes M_{\text{scalar}}$, constant | unchanged |
| Spatial operator | assembled $A^{\text{wave}} + A^{\text{adv}} + C$ | matrix-free residual $R(h,u,v)$ per stage |
| Volume integrals | constant-coefficient bilinear | quadratic at quadrature points |
| Face fluxes | Godunov + scalar upwind matrices | state-dependent, same diag/neigh loop |
| Coriolis | separate $C$ matrix | absorbed into PV term $(\zeta+f)v$ |
| Time integrator | explicit RK4 | explicit RK4 |

---

### 8. Semi-Discrete Form

$$M\frac{d\mathbf{U}}{dt} = R(\mathbf{U}), \qquad \mathbf{U} = (h, u, v)^\top,$$

where $M = I_3 \otimes M_{\text{scalar}}$ and the residual decomposes as

$$R(\mathbf{U}) = R_h(\mathbf{U}) + R_B(\mathbf{U}) + R_{\text{rot}}(\mathbf{U}),$$

assembled in a single pass over all cells and faces.

**Field evaluation.** Each scalar field is stored as a DG coefficient vector and
evaluated at quadrature points via `FeExpressionFeProjection`:

$$h(x_q) = \sum_i h_i\,\phi_i(\xi_q).$$

Nonlinear coefficients $F = (hu, hv)$, $B$, and $\zeta + f$ are composed from
these projections; evaluation is compile-time fused with no temporaries.

---

### 9. Residual: Mass Equation

**Equation.** $\partial_t h + \nabla\cdot F = 0$, $F = (hu, hv)$.

**Weak form** (integration by parts on cell $K$):

$$\int_K \partial_t h\,\phi\,dK = \int_K F\cdot\nabla\phi\,dK - \int_{\partial K}\hat{F}\cdot n\,\phi\,dA.$$

Face flux (central + stabilization $\alpha$, see Section 12):

$$\hat{F}\cdot n = \tfrac{1}{2}(F^- + F^+)\cdot n + \alpha\,(h^- - h^+).$$

Assembled weak forms per cell $K$:

| Weak form | Expression |
|-----------|------------|
| `wf_vol_h` | $F\cdot\nabla\phi$ |
| `wf_face_dh` | $-\bigl(\tfrac{1}{2}F\cdot n + \alpha\,h\bigr)\phi$ |
| `wf_face_nh` | $+\bigl(\tfrac{1}{2}F\cdot n + \alpha\,h\bigr)\phi^+$ |

---

### 10. Residual: Bernoulli Gradient

**Equations.** $\partial_t u + \partial_x B = 0$, $\partial_t v + \partial_y B = 0$,
with $B = gh + \frac{1}{2}(u^2+v^2)$.

**Weak form** (integration by parts):

$$\int_K \partial_i B\,\phi\,dK = -\int_K B\,\partial_i\phi\,dK + \int_{\partial K}\hat{B}\,n_i\,\phi\,dA.$$

Assembled weak forms per cell $K$ ($i \in \{x,y\}$, stabilization $\alpha$ on velocity jumps,
$w = u$ for $x$-eq and $w = v$ for $y$-eq):

| Weak form | Expression |
|-----------|------------|
| `wf_vol_Bi` | $B\,\partial_i\phi$ |
| `wf_face_dBi` | $-\bigl(\tfrac{1}{2}B\,n_i + \alpha\,w\bigr)\phi$ |
| `wf_face_nBi` | $+\bigl(\tfrac{1}{2}B\,n_i + \alpha\,w\bigr)\phi^+$ |

---

### 11. Residual: PV/Rotation Coupling

Volume-only source (no face term):

- **u-eq:** $+(\zeta+f)\,v\,\phi$
- **v-eq:** $-(\zeta+f)\,u\,\phi$

The depth $h$ in $qhv = \frac{\zeta+f}{h}\cdot hv$ cancels; no division by depth appears.

**Vorticity reconstruction.** How $\zeta$ is built for this residual term is
selectable via `vorticity_reconstruction` in the JSON parameter file (default
`elementwise`); it does **not** affect the diagnostic $\zeta$ used for
`enstrophy`/`potential_enstrophy` (§14), which always uses the strong-form $L^2$
projection below, regardless of this option — so those columns stay directly
comparable across both choices.

| Option | $\zeta$ | Notes |
|--------|---------|-------|
| `elementwise` (default) | $\partial_x v - \partial_y u$, evaluated locally per element by differentiating the DG expansion at quadrature points | No extra linear solve per RK stage; bit-identical to the pre-option behaviour |
| `weak_curl_upwind` | Weak curl $(\zeta,\phi)_K = -(\mathbf u,\nabla^\perp\phi)_K + \langle\phi,\mathbf u^{\gamma}\!\cdot\mathbf t\rangle_{\partial K}$, with the single-valued numerical trace $\mathbf u^{\gamma} = \{\{\mathbf u\}\} + \tfrac{\gamma}{2}\,s_F\,(\mathbf u^- - \mathbf u^+)$ evaluated pointwise at the face quadrature points ($\mathbf u^-$ own, $\mathbf u^+$ neighbour, $\mathbf t$ the own tangent, $\gamma$ = `vorticity_upwind_strength`: 0 average trace, 1 upwind). The sign $s_F$ is one per face, the sign of the face-averaged $\{\{\mathbf u\}\}\cdot\mathbf n$, so both sides pick the same upwind side. Solved via a cached dense per-cell mass inverse (no PETSc solve, since $M_s$ is exactly block-diagonal per cell) | Introduces dissipation into the $\zeta$ reconstruction itself, to damp grid-scale noise (e.g. on `unstable_jet`) without APVM's first-order accuracy loss |

Both are implemented in `swe_assembly.hpp`: `reconstructZeta()` dispatches
per stage; `curlUpwindTrace()` fills a `FeExpressionFacePointsNeedNeigh` leaf
with $\mathbf u^{\gamma}\cdot\mathbf t$ at the face quadrature points, from both
sides' ghosted values, for `weak_curl_upwind`.

**Linear limit.** For small-amplitude perturbations ($u,v = O(\epsilon)$ about
rest), $\zeta = O(\epsilon)$ as well, so $\zeta v = O(\epsilon^2)$ is dropped
while $fv = O(\epsilon)$ is retained: $(\zeta+f)v \to fv$, recovering the
Coriolis operator $C$ from Part I. Note vorticity itself need not vanish in
the linear regime — it is the quadratic term $\zeta v$ that is negligible,
not $\zeta$.

---

### 12. Face Flux Stabilization

For each internal face with outward normal $n$, the stabilized numerical flux for a
scalar field $q$ is

$$\hat{q}^{\text{num}} = \underbrace{\tfrac{1}{2}(q^- + q^+)}_{\text{central}} + \alpha\,(q^- - q^+),$$

where $\alpha$ is the stabilization coefficient. The same $\alpha$ is applied to all
three equations ($h$, $u$, $v$). All methods are implemented in `stabCoeff()` in
`swe_assembly.hpp`; selected via `stabilization_method` in the JSON parameter file,
scaled by dimensionless multiplier $p$ = `stabilization_parameter` (default 1.0).

| Method | $\alpha$ | Notes |
|--------|----------|-------|
| `global_rusanov` | $\frac{p}{2}\sqrt{gh_0}$ | Constant global wave speed |
| `local_rusanov` | $\frac{p}{2}\sqrt{g\,\bar{h}_K}$ | Face-trace average of depth, varies per cell |
| `local_hll` | $p\,\frac{\lvert s_L s_R\rvert}{s_R - s_L}$ | HLL (Harten-Lax-van Leer) signal speeds; less dissipative for asymmetric flows |

With $p=0$ every method reduces to the central flux ($\alpha=0$, no dissipation).

For `local_hll`, the coefficient derives from the two-wave HLL solver (Harten, Lax & van
Leer 1983). The HLL flux is

$$F^{\mathrm{HLL}} = \frac{s_R F^- - s_L F^+ + s_L s_R(q^+ - q^-)}{s_R - s_L},$$

Expanding the central part using $\{\{F\}\} = (F^- + F^+)/2$ and $[\![F]\!] = F^+ - F^-$:

$$F^{\mathrm{HLL}} = \{\{F\}\} - \frac{s_R + s_L}{2(s_R - s_L)}[\![F]\!] + \frac{s_L s_R}{s_R - s_L}[\![q]\!],$$

which identifies the diffusion coefficient $\alpha = -s_L s_R/(s_R - s_L) = \lvert s_L s_R\rvert/(s_R - s_L)$
(positive when $s_L < 0 < s_R$).

**Implementation note.** The code uses the arithmetic-mean central flux $\{\{F\}\}$ (which
arises naturally from integration by parts) and the HLL diffusion coefficient $\alpha$, but
drops the middle flux-jump term $\tfrac{s_R+s_L}{2(s_R-s_L)}[\![F]\!]$. That term is
exactly zero when $s_R + s_L = 0$ (i.e. $\bar{u}_n = 0$, symmetric flow), so the scheme
is exact HLL for zero background flow and "HLL-inspired diffusion with arithmetic-mean
central flux" in the general case. This is a standard choice in DG methods.

Signal speeds are estimated from face-adjacent trace averages:

$$s_L = \min\!\bigl(\bar{u}_n^- - c^-,\;\bar{u}_n^+ - c^+\bigr), \qquad s_R = \max\!\bigl(\bar{u}_n^- + c^-,\;\bar{u}_n^+ + c^+\bigr),$$

where $c^\pm = \sqrt{g\bar{h}^\pm}$ are the local gravity-wave speeds and
$\bar{u}_n^\pm = \bar{\mathbf{u}}^\pm \cdot n$ are the normal velocities from the
left ($-$) and right ($+$) sides. $\bar{h}^\pm$, $\bar{\mathbf{u}}^\pm$ are quadrature-weighted
averages of each side's trace along the shared face (not a volume-averaged cell mean) —
these coincide only for order-0 (piecewise-constant) fields; for $p>0$ they can differ
from the true bulk cell average. When $\bar{u}_n = 0$
(symmetric flow), $s_L = -c$ and $s_R = c$, giving
$\alpha = c^2/(2c) = c/2$, which matches `local_rusanov` with $p = 1$.

---

### 13. Assembly Structure

**Shared projections.** All residual terms are built once per RK stage in `NLProjections`:

```cpp
struct NLProjections {
    la::Vector h_vec, u_vec, v_vec;   // scalar DOF vectors (declared first)
    ProjExpr   h_fe, u_fe, v_fe;       // hold const& to the vectors above
    la::Vector zeta_vec;               // reconstructed vorticity (see §11)
    ProjExpr   zeta_fe;                 // holds const& to zeta_vec

    NLProjections(const la::Vector& u, const DGContext& ctx)
        : h_vec(la::extractComponent(u, ctx.dof_handler, 0)), ...
          h_fe(h_vec, ctx.fe_space, ctx.dof_handler), ...
          zeta_fe(zeta_vec, ctx.fe_space, ctx.dof_handler)
};
```

`zeta_vec`/`zeta_fe` are only populated (by `reconstructZeta()`, once per RK
stage) when `vorticity_reconstruction != "elementwise"`; the elementwise
option reads `grad_u`/`grad_v` directly instead (§11) and never touches them.

**Single integrator pass.** All 11 weak forms (5 volume + 6 face) are registered
with one `WeakFormIntegratorSimplexify` for a single traversal of cells and faces.
Shared projection objects call `precompute` only once per cell.

**Block scatter.** All nonlinear weak forms assemble into a single scalar block 0.
Results are scattered to the global blocked RHS via `addComponent`:

```cpp
vulpes::la::addComponent(rhs_h, rhs, 0);  // h -> block 0
vulpes::la::addComponent(rhs_u, rhs, 1);  // u -> block 1
vulpes::la::addComponent(rhs_v, rhs, 2);  // v -> block 2
```

The mass solve $M^{-1}R$ is applied component-wise using $M_{\text{scalar}}$.

---

### 14. Diagnostics

**Output cadence.** Two parameters of `Space-time discretization` set the
output, both in seconds (the units of `T_final`):

- `diagnostics_interval` (default 3600): `computeDiagnostics` runs on the
  current solution every interval and gives one row of the per-experiment CSV
  (`<name>_diagnostics.csv`, written row by row), one log line and the
  divergence check.
- `snapshot_interval` (default 86400): every interval the solution (`sol`) and
  the vorticity, PV and kinetic energy fields (`diag`) are written as VTU
  (PVTU in parallel) files, `<name>_<series>_t<ms>`, and listed in
  `<name>_sol.pvd` and `<name>_diag.pvd`. Each file is written when taken and
  each `.pvd` is rewritten after it, so a run stopped early keeps valid
  collections. It is rounded to a multiple of `diagnostics_interval`, with a
  warning.

The initial and final states always get a diagnostics row and a snapshot; the
exact solution and the error (`sol_exact`, `sol_error`) are written once, at
the final time. `sol_error` holds, per field, the evolution error
u_h - Proj(u_exact) and the total error u_h - u_exact at the visualization
vertices, and the cell mean of the total error as cell data
(`swe_total_error_mean_<field>`, integrated with the error-norm quadrature). The time step is
$\Delta t = D/\lceil D/\Delta t_{\mathrm{CFL}}\rceil$ with
$D = \min(\texttt{diagnostics\_interval}, T_{\mathrm{final}})$, so it never
exceeds the CFL step and the outputs fall exactly on multiples of $D$. When
$T_{\mathrm{final}}$ is not a multiple of $\Delta t$ the last step is
shortened to end at $T_{\mathrm{final}}$.

Columns and formulas of the diagnostics CSV:

**Note:** `enstrophy` and `potential_enstrophy` below always use the strong-form
$L^2$-projected $\zeta$ (`computeVorticity`), independent of the
`vorticity_reconstruction` option driving the residual's rotational term (§11) —
so these columns are directly comparable across both residual choices in
every run, not a readout of whichever reconstruction happens to be active.

| CSV column | Formula | Notes |
|------------|---------|-------|
| `mass_h`, `mass_u`, `mass_v` | $\int_\Omega q\,d\Omega$ for $q \in \{h, u, v\}$ | Should be conserved for $h$; $u,v$ monitored for drift |
| `L2_h`, `L2_u`, `L2_v` | $\|q\|_{L^2}$ for each field | Square root of mass-matrix inner product |
| `kinetic_energy` | $\mathrm{KE} = \tfrac{1}{2}(\|u\|^2 + \|v\|^2)$ | Computed from $L^2$ norms; no extra quadrature |
| `potential_energy` | $\mathrm{PE} = \tfrac{1}{2}g\int_\Omega (h_0 + h)^2\,d\Omega$ | Full depth $h_0 + h$ (perturbation $h$ for linear, total for nonlinear) |
| `total_energy` | $E = \mathrm{KE} + \mathrm{PE}$ | Should be conserved up to numerical dissipation |
| `enstrophy` | $Z = \tfrac{1}{2}\int_\Omega \zeta^2\,d\Omega$ | $\zeta = \partial_x v - \partial_y u$ projected via $M_s\zeta = T_x v - T_y u$ |
| `potential_enstrophy` | $Q = \tfrac{1}{2}\int_\Omega \frac{(\zeta+f)^2}{h_0+h}\,d\Omega$ | Conserved invariant of the continuous SWE; not guaranteed to be conserved discretely, monitored for drift like `total_energy` |

**Vorticity projection** (used for enstrophy and scalar snapshot exports):

$$M_{\text{scalar}}\,\zeta = T_x v - T_y u, \qquad T_{x,ij} = \int_K \phi_i\,\partial_x\phi_j\,dK.$$

**Potential vorticity** (pointwise at submesh vertices, written to VTK snapshots):

$$q = \frac{\zeta + f}{h_0 + h}.$$

---

### 15. Benchmarks (Nonlinear SWE)

All benchmarks run on the periodic unit square $[0,1]^2$ with `equation_set = nonlinear_swe`.

#### `linear_plane_wave` (convergence)

IC: $h = h_0 + A(\sin(2\pi x) + \sin(2\pi y))$, $u = v = 0$. With $A \ll h_0$ the
nonlinear terms are small and convergence is $O(h^{p+1})$. The exact solution is the
linear wave solution (valid in the weakly nonlinear regime). Stabilization not required
for this smooth, low-amplitude IC.

#### `linear_inertia_gravity_wave` (convergence, $f \neq 0$)

Poincaré wave IC with amplitude $A \ll h_0$. The IC has $O(1)$ velocity magnitude and
requires face stabilization for stability. With `local_rusanov` or `local_hll`,
convergence is $O(h^{p+1})$ in the weakly nonlinear regime.

#### `zonal_geostrophic_balance` (steady state)

IC: $u = U_0\sin(2\pi y)$, $v = 0$, $h = h_0 + \frac{fU_0}{g\cdot 2\pi}\cos(2\pi y)$.
Exact steady state for both `linear_swe` and `nonlinear_swe`. Error should converge to
machine precision as the mesh is refined, confirming that the nonlinear solver preserves
geostrophic balance.

#### `balanced_jet` (steady state)

IC: $u(y) = U_0\sin^{81}(2\pi y)$, $v = 0$, $h_{\text{bal}}$ from quadrature.
Also an exact nonlinear steady state. Spurious drift at refinement measures
discretisation error in geostrophic balance preservation. (Peixoto & Schreiber 2019.)

#### `stationary_vortex` (steady state)

Cyclonic vortex centred at $(L_x/2, L_y/2)$ in gradient-wind balance
$u_\theta^2/r + f u_\theta = g\,\partial_r h$, so the exact solution is the IC. Its peak speed
`vortex_u0` is reached at $R$ = `vortex_radius_fraction` $\cdot L_x$, and
`vortex_profile` selects the shape:

- `gaussian` (default): $u_\theta = U (r/R)\,e^{(1-(r/R)^2)/2}$ with the depth in closed
  form. Its tail at the domain edge is not periodic, which leaves a small error floor.
- `cos_bump`: $h = h_0 - D\cos^{2n}(\pi r/(2r_0))$ for $r < r_0$ and $h_0$ outside
  ($n$ = `vortex_bump_power`, default 4), with $u_\theta$ the root of the balance that
  vanishes with $\partial_r h$. $D$ and $r_0$ are derived (and printed) so that
  $u_\theta$ peaks at $U$ at $R$. The state is exactly periodic for
  $r_0 < \min(L_x, L_y)/2$ and $f \ge 0$, with $u \in C^{2n-2}$ and $h \in C^{2n-1}$.

#### `unstable_jet` (qualitative)

Balanced jet IC perturbed by two Gaussian depth bumps to trigger barotropic
instability (Peixoto & Schreiber 2019, sec. 6.3):

$$h = h_{\text{bal}}(y) + A\bigl[e^{-k\,d_1} + e^{-k\,d_2}\bigr], \qquad d_i = (\Delta x_i)^2 + (\Delta y_i)^2,$$

where distances are computed with periodic wrapping, bump centres are at
$(0.85, 0.75)$ and $(0.15, 0.25)$, $A$ = `jet_pert_amp`, and $k=1000$, as in
Peixoto & Schreiber (2019, eq. 44). Velocity IC is the same as
`balanced_jet`. No exact solution; targets vortex roll-up and shear-layer
instability visible in vorticity/PV diagnostics.

#### `cosine_pulse` (qualitative)

Cosine-bump depth IC. Visual inspection of wave dispersion, symmetry, and
conservation properties under the nonlinear dynamics.

---

### 16. Benchmark Sweep Script

`benchmark_swe.py` runs `swe_main` over a grid of mesh set x polynomial order x
stabilization parameter combinations (e.g. 3 mesh sets x orders 1-4 x
stabilization parameters 0.1-0.5 = 60 runs), each a full convergence sweep
over its mesh set's levels (`do_convergence=true` in the base JSON already
loops over all mesh levels in one `swe_main` invocation).

**Config-driven.** All settings live in a JSON (default `benchmark.json` next
to the script) so day-to-day use only means editing that file: `base_json`
(starter parameter file to sweep from), `mesh_sets` (name -> `.txt` mesh list
or single `.vtu`, or an object overriding
`mesh_levels`/`do_convergence`/`stabilization_parameters`/`orders` for that
one set), `orders`, `stabilization_parameters`, `resume`,
`parameter_overrides` (optional `section -> key -> value` applied to
`base_json` before any per-run sweep values), and an `execution` block
(`mode: "local"` or `"apptainer"`, `jobs` = concurrent runs, `threads_per_run`
= `OMP_NUM_THREADS`/`MKL_NUM_THREADS`/`OPENBLAS_NUM_THREADS` per run). The
`apptainer` mode wraps the same sweep for cluster use: `apptainer_bin exec
sif_path mpirun_bin -n n_procs executable <json>`. `mpirun_bin` may itself
carry extra arguments as a single string (e.g. `"mpirun --bind-to none"`,
split with `shlex`) for cluster-specific MPI launcher flags.

**Path conventions.** Runs write under `<output root>/<config name>/`, where
the output root comes from `--output-root` or the `VULPES_OUTPUT_ROOT`
environment variable (the script refuses to run without one) and the config
name is the config file's name without `.json`. `base_json` and `run_cwd` are
resolved relative to the CONFIG file's own directory, not the script's, so a
config can live anywhere (e.g. a separate sweep workspace outside this
folder) while still finding a tracked base parameter file here via a `../..`
path. `mesh_sets` and the `execution.executable`/`apptainer.*` paths are
resolved relative to `run_cwd` (default the `build/` directory), matching
the convention already used inside the `*.json` parameter files themselves
(a relative `mesh_path` such as `"../meshes/..."` assumes a `build/`-rooted
working directory, as in `test/run_all_examples.sh`). Each
run's generated config gets the resolved absolute `output_path` written in,
so it is correct regardless of `run_cwd`.

**Per-combo output.** Each combo gets its own generated parameter JSON
(`<output root>/<config name>/<mesh_set>/_configs/<run_id>.json`), its own log capturing
everything the run would print to screen
(`<output root>/<config name>/<mesh_set>/logs/<run_id>.log`), and a row in
`<output root>/<config name>/benchmark_manifest.csv` (status, return code, duration, log
path) appended as each run finishes. Status is `OK` (exit code 0), `DIVERGED`
(exit code 3: a non-finite solution or `total_energy`/`enstrophy` growing past
`kDivergenceGrowthFactor` times its initial value; still a complete, usable
run, just stopped before its requested final time) or `FAIL` (any other exit
code). `resume` (config file or `--resume`/`--no-resume` on the command
line) skips combos already marked `OK` or `DIVERGED` in the manifest, so an
interrupted sweep can just be rerun.

**Execution.** Combos run concurrently via a thread pool sized by
`execution.jobs` (`subprocess.run` releases the GIL while waiting, so plain
threads are sufficient here). The script warns (without blocking) if
`jobs * threads_per_run` (times `n_procs` MPI ranks per job in `apptainer`
mode) exceeds the machine's *physical* core count — read from
`/proc/cpuinfo`, falling back to the logical (SMT) count if unparseable —
since this FP-heavy assembly code sees little benefit from SMT siblings.
Uses only the Python standard library (`json`, `subprocess`,
`concurrent.futures`, `csv`, ...) so no devcontainer or Apptainer image
changes are needed.

**Long-running sweeps.** A full sweep can take hours; run it detached so it
survives a disconnected session:

```bash
nohup python3 benchmark_swe.py benchmark.json --output-root <dir> > benchmark_swe.out 2>&1 &
```

then monitor with `tail -f benchmark_swe.out` (sweep-level progress),
`tail -f <output root>/<config name>/<mesh_set>/logs/<run_id>.log` (a single run), or
`cat <output root>/<config name>/benchmark_manifest.csv` (completed/failed runs).

A config need not live next to the script. Sweep configs kept in a
`benchmarks/configs/` folder at the repo root (ignored by git) are run from
inside `benchmarks/` instead:

```bash
cd benchmarks
nohup python3 ../examples/assembly/shallow_water/benchmark_swe.py configs/steady.json > logs/steady.out 2>&1 &
```

---

## Literature

**Geophysical / vector-invariant DG:**
- K. Ricardo, D. Lee, K. Duru, *Conservation and stability in a DG method for the
  vector invariant spherical SWE* (2023). [arXiv:2303.17120](https://arxiv.org/abs/2303.17120).
- G. Fu, *A high-order velocity-based DG scheme for the SWE* (2022).
  [arXiv:2201.13040](https://arxiv.org/abs/2201.13040).
- C. J. Cotter, *Compatible FE methods for geophysical fluid dynamics*, Acta Numerica
  32 (2023). [arXiv:2302.13337](https://arxiv.org/abs/2302.13337).

**Conservative DG-SWE:**
- N. Wintermeyer et al., *Entropy stable nodal DG for the 2D SWE*, JCP (2017).
  [arXiv:1509.07096](https://arxiv.org/abs/1509.07096).
- N. Wintermeyer et al., *Entropy stable DG with wet/dry fronts*, JCP (2018).
  [arXiv:1804.02221](https://arxiv.org/abs/1804.02221).
- H. Ranocha, *SWE: split-form, entropy stable, well-balanced, positivity preserving*,
  GEM (2016). [arXiv:1609.08029](https://arxiv.org/abs/1609.08029).

**Entropy correction:**
- R. Abgrall, *A general framework for schemes satisfying additional conservation
  relations*, JCP (2018). [arXiv:1711.10358](https://arxiv.org/abs/1711.10358).

**Semi-implicit / IMEX:**
- M. Dumbser, V. Casulli, *Staggered semi-implicit spectral DG for the SWE*,
  AMC (2013).

**Aliasing / resolution-dependent stabilization:**
- G. J. Gassner, D. A. Kopriva, *A comparison of the dispersion and dissipation
  errors of Gauss and Gauss-Lobatto discontinuous Galerkin spectral element
  methods*, SIAM J. Sci. Comput. 33(5) (2011). Background for the
  resolution-dependent instability seen in the `benchmark_swe.py` sweep
  (Section 16): with a fixed, under-dissipative `stabilization_parameter`
  (Section 12), refining the mesh resolves more near-grid-scale modes that a
  weak Rusanov/HLL flux barely damps, so runs that are stable on coarse
  meshes can blow up on fine ones at the same parameter value.

**Primary application benchmark:**
- P. S. Peixoto, M. Schreiber, *Semi-Lagrangian Exponential Integration with
  Application to the Rotating SWE*, SIAM J. Sci. Comput. (2019).
  [doi:10.1137/18M1206497](https://doi.org/10.1137/18M1206497).
