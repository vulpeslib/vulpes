// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_DG_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_DG_ASSEMBLY_HPP_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

#include <Eigen/Eigenvalues>

#include "examples/assembly/shallow_water/swe_physics.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"
#include "vulpes/utils/pcout.hpp"

namespace shallow_water_example {

using index_t = int32_t;
using MeshType = vulpes::geometry::Mesh2D<real_t, index_t>;
using ParallelMeshType = vulpes::geometry::ParallelMesh<MeshType>;
using FeSpaceType = vulpes::fe::FeSpaceModalLegendreDQ<dim>;

// Container for DG objects that are shared across assembly and diagnostics.
template <typename Mesh = MeshType>
struct DGContext {
  using CellManagerType = vulpes::assemble::CellManager<Mesh, FeSpaceType>;
  using DofHandlerType = vulpes::dofs::DofHandler<Mesh>;

  FeSpaceType fe_space;
  CellManagerType cell_manager;
  DofHandlerType dof_handler;

  explicit DGContext(const Mesh& mesh, std::size_t order)
      : fe_space(order), cell_manager(mesh, fe_space), dof_handler(mesh) {
    dof_handler.distributeDofs(fe_space);
    if constexpr (Mesh::parallel()) {
      dof_handler.renumberMpiSubdomainWise();
    }
    dof_handler.finalize();
  }
};

/**
 * @class DGAssembly
 * @brief Discontinuous Galerkin (DG) assembly for the shallow water
 * equations.
 *
 * This class assembles the matrices and nonlinear operators for the
 * vector-valued shallow water system using modal DG methods. The system
 * variables are (h, u, v), representing water height and velocities.
 *
 */
template <typename Mesh = MeshType>
class DGAssembly {
 public:
  using CellManagerType = vulpes::assemble::CellManager<Mesh, FeSpaceType>;
  using DofHandlerType = vulpes::dofs::DofHandler<Mesh>;

  DGAssembly(
      const Mesh& mesh,
      const ShallowWaterPhysics& physics,
      std::size_t polynomial_order)
      : m_mesh(mesh),
        m_context(mesh, polynomial_order),
        m_physics(physics),
        m_mass(m_context.dof_handler, vulpes::la::SparseMatrix::Block, NFields),
        m_linear_operator(
            m_context.dof_handler, vulpes::la::SparseMatrix::Block, NFields),
        m_T_x(m_context.dof_handler, vulpes::la::SparseMatrix::Plain, 1),
        m_T_y(m_context.dof_handler, vulpes::la::SparseMatrix::Plain, 1),
        m_mass_scalar(
            m_context.dof_handler, vulpes::la::SparseMatrix::Plain, 1) {}

  // ------------------------------------------------------------------
  // Assemble the preassembled operators required by the active equation set:
  //   - "vector" mass matrix M: every integrator + L2 projection;
  //   - scalar diagnostic matrices:
  //     (T_x, T_y, M_scalar - for vorticity and projections);
  //   - linear spatial operator A:  only for the linear_swe equation set.
  // The nonlinear_swe path is matrix-free, so it needs nothing beyond the mass
  // and scalar operators.
  // ------------------------------------------------------------------
  void assembleSystem() {
    pcout
        << "[integration] policy: " << m_physics.integrationType()
        << (useQfreeNoProjection()
                ? " (qfree for polynomial forms; simplexify for advection face)"
                : " (all forms via simplexify)")
        << std::endl;
    assembleMass();
    assembleScalarOperators();
    if (m_physics.equationSet() == "linear_swe") {
      assembleLinearOperator();
    }
  }

  // ------------------------------------------------------------------
  // Mass matrix: M_ij = int_K phi_j . phi_i dK   (always assembled).
  // Block-diagonal: each field (h, u, v) has its own scalar mass block.
  // Reused by time integration and by all L2 projection calls via component
  // extraction from the blocked operator.
  // ------------------------------------------------------------------
  void assembleMass() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);
    auto wf_mass = fe::inner(U, V);

    // M_ij = int_K phi_j . phi_i is a pure polynomial bilinear form, so it is
    // qfree-admissible with no coefficient projection. Both qfree policies use
    // qfree here; simplexify_only keeps Gauss quadrature.
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    auto run = [&](auto& integ) {
      for (index_t cell_id = 0; cell_id < m_mesh.nLocEntity(Mesh::self_dim);
           ++cell_id) {
        integ.integrate(cell_id);
        const auto ii = cell_to_dof[cell_id];
        const auto local_mass = integ.getIntegral(&wf_mass);
        m_mass.insertValuesBlocked(local_mass, ii, ii);
      }
    };
    if (useQfreeNoProjection()) {
      assemble::WeakFormIntegratorQFree integ(
          m_mesh, m_context.cell_manager, std::tuple(&wf_mass));
      run(integ);
    } else {
      assemble::WeakFormIntegratorSimplexify integ(
          m_mesh, m_context.cell_manager, std::tuple(&wf_mass));
      run(integ);
    }
    m_mass.compress();
  }

  // ------------------------------------------------------------------
  // Trial-gradient stiffness matrices and scalar mass for vorticity
  // (always assembled; used for vorticity diagnostics and per-field
  // L2 projection in both the linear and nonlinear paths).
  //
  // T_x_{ij} = int_K phi_i * d_x(phi_j) dx  (gradient on TRIAL)
  // T_y_{ij} = int_K phi_i * d_y(phi_j) dx
  // M_s_{ij} = int_K phi_i * phi_j dx       (scalar mass matrix)
  //
  // Assembled as inner(e_x, grad(U_s)) * V_s (qfree-admissible):
  //   int_K inner([1,0], grad(phi_j)) * phi_i dx = int_K d_x(phi_j)*phi_i dx
  //
  // computeVorticity solves: M_s * zeta = T_x * v_vel - T_y * u_vel
  //   using plain vmult.
  //
  // ------------------------------------------------------------------
  void assembleScalarOperators() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    fe::TrialFunction<FeSpaceType, 0, 1> U_s(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, 1> V_s(m_context.fe_space);

    // T_x_{ij} = int_K phi_i * d_x(phi_j) dK = int_K inner(e_x, grad(phi_j)) *
    // phi_i dK T_y_{ij} = int_K phi_i * d_y(phi_j) dK = int_K inner(e_y,
    // grad(phi_j)) * phi_i dK e_x = [1,0], e_y = [0,1] encoded as make_vec of
    // constants for evaluatePoly.
    const fe::FeExpressionConstant<dim> c_1(1.0);
    const fe::FeExpressionConstant<dim> c_0(0.0);
    const auto e_x_vec = fe::make_vec(c_1, c_0);  // [1, 0]
    const auto e_y_vec = fe::make_vec(c_0, c_1);  // [0, 1]
    auto wf_tx = fe::inner(e_x_vec, fe::grad(U_s)) * V_s;
    auto wf_ty = fe::inner(e_y_vec, fe::grad(U_s)) * V_s;
    auto wf_ms = fe::inner(U_s, V_s);

    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    const index_t n_loc_cells = m_mesh.nLocEntity(Mesh::self_dim);

    // Scalar mass M_s = int_K phi_i phi_j is a pure polynomial bilinear form;
    // assemble it in its own loop so it can use qfree (no projection overhead).
    // Also cache each cell's dense local block inverse: M_s is exactly
    // block-diagonal per cell (wf_ms has no face term, no fe::neigh(...)), so
    // this lets vorticity_reconstruction's per-stage reconstruction (NL-4)
    // invert it via cheap per-cell dense algebra instead of a PETSc solve
    // every RK stage. One-time cost, computed here alongside m_mass_scalar
    // since integ.getIntegral(&wf_ms) already produces this block per cell.
    m_mass_scalar_inv_local.resize(n_loc_cells);
    auto run_ms = [&](auto& integ) {
      for (index_t cell_id = 0; cell_id < n_loc_cells; ++cell_id) {
        integ.integrate(cell_id);
        const auto ii = cell_to_dof[cell_id];
        const auto local_ms = integ.getIntegral(&wf_ms);
        m_mass_scalar.insertValuesBlocked(local_ms, ii, ii);
        m_mass_scalar_inv_local[cell_id] = local_ms.inverse();
      }
    };
    if (useQfreeNoProjection()) {
      assemble::WeakFormIntegratorQFree integ(
          m_mesh, m_context.cell_manager, std::tuple(&wf_ms));
      run_ms(integ);
    } else {
      assemble::WeakFormIntegratorSimplexify integ(
          m_mesh, m_context.cell_manager, std::tuple(&wf_ms));
      run_ms(integ);
    }
    m_mass_scalar.compress();

    auto run_grad = [&](auto& integ) {
      for (index_t cell_id = 0; cell_id < n_loc_cells; ++cell_id) {
        integ.integrate(cell_id);
        const auto ii = cell_to_dof[cell_id];
        const auto local_tx = integ.getIntegral(&wf_tx);
        const auto local_ty = integ.getIntegral(&wf_ty);
        m_T_x.insertValuesBlocked(local_tx, ii, ii);
        m_T_y.insertValuesBlocked(local_ty, ii, ii);
      }
    };
    if (useQfreeNoProjection()) {
      assemble::WeakFormIntegratorQFree integ(
          m_mesh, m_context.cell_manager, std::tuple(&wf_tx, &wf_ty));
      run_grad(integ);
    } else {
      assemble::WeakFormIntegratorSimplexify integ(
          m_mesh, m_context.cell_manager, std::tuple(&wf_tx, &wf_ty));
      run_grad(integ);
    }
    m_T_x.compress();
    m_T_y.compress();

    m_scalar_solver.setType(vulpes::la::LinearSolver::PrecondOnly);
    m_scalar_solver.setPreconditioner(utilities::massMatrixPC<Mesh>());
    m_scalar_solver.setOperators(m_mass_scalar);
  }

  // ------------------------------------------------------------------
  // Linear spatial operator A so the semi-discrete system reads
  //   M dU/dt = A U + F(t).
  // Three physically independent contributions, each gated on its driving
  // parameter and ACCUMULATED (insertValuesBlocked adds until compress) into
  // the single operator m_linear_operator:
  //   wave       -- gravity waves        gated on g*h0 > 0
  //   advection  -- background velocity  gated on |u_0| > 0
  //   Coriolis   -- rotation             gated on |f| != 0
  // Kept as separate builders so a future IMEX split can target distinct
  // matrices (wave implicit, advection/Coriolis explicit) without
  // restructuring the assembly.  Called only for the linear_swe equation set.
  // ------------------------------------------------------------------
  void assembleLinearOperator() {
    assembleLinearWaveOperator();
    assembleLinearAdvectionOperator();
    assembleLinearCoriolisOperator();
    m_linear_operator.compress();
  }

  // Gravity-wave operator: volume flux-Jacobian terms + central Godunov face
  // flux with |A(n)| dissipation.  Gated on g*h0 > 0.
  void assembleLinearWaveOperator() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    const real_t h0 = m_physics.depthConst();
    const real_t g = m_physics.gravity();
    if (g * h0 <= 0.0) {
      return;
    }

    // Scalar per-block test phi^k_i and trial phi^l_j functions -- same
    // blocked FE space, one block selected per factor.  Both simplexify
    // (evaluate<J,I>) and qfree (evaluatePoly(bi,bj)) route via block index.
    fe::TestFunction<FeSpaceType, h_test_i, h_test_i + 1> V_h(
        m_context.fe_space);
    fe::TestFunction<FeSpaceType, u_test_i, u_test_i + 1> V_u(
        m_context.fe_space);
    fe::TestFunction<FeSpaceType, v_test_i, v_test_i + 1> V_v(
        m_context.fe_space);
    fe::TrialFunction<FeSpaceType, h_trial_j, h_trial_j + 1> U_h(
        m_context.fe_space);
    fe::TrialFunction<FeSpaceType, u_trial_j, u_trial_j + 1> U_u(
        m_context.fe_space);
    fe::TrialFunction<FeSpaceType, v_trial_j, v_trial_j + 1> U_v(
        m_context.fe_space);

    // Row vectors of the SWE flux Jacobians A_x and A_y (nonzero blocks only):
    //   A_x: col(h) = [0, g, 0]^T,  col(u) = [h0, 0, 0]^T
    //   A_y: col(h) = [0, 0, g]^T,  col(v) = [h0, 0, 0]^T
    // Stored as 2-vectors [cx, cy] for inner(c, grad(phi^k_i)).
    const fe::FeExpressionConstant<dim> c_h0(h0);
    const fe::FeExpressionConstant<dim> c_g(g);
    const fe::FeExpressionConstant<dim> c_0(0.0);
    const fe::FeExpressionConstant<dim> c_1(1.0);
    const auto cx_h0 = fe::make_vec(c_h0, c_0);  // [h0,  0]
    const auto cy_h0 = fe::make_vec(c_0, c_h0);  // [ 0, h0]
    const auto cx_g = fe::make_vec(c_g, c_0);    // [ g,  0]
    const auto cy_g = fe::make_vec(c_0, c_g);    // [ 0,  g]

    // ------------------------------------------------------------------
    // Volume: int_K sum_{k,l} inner(A_{kl}, grad(phi^k_i)) * phi^l_j dK
    // Nonzero (test_k, trial_l) blocks of the SWE flux Jacobians:
    //   (h,u): inner([h0, 0], grad(V_h)) * U_u
    //   (h,v): inner([ 0,h0], grad(V_h)) * U_v
    //   (u,h): inner([ g, 0], grad(V_u)) * U_h
    //   (v,h): inner([ 0, g], grad(V_v)) * U_h
    // ------------------------------------------------------------------
    auto wf_cell = fe::inner(cx_h0, fe::grad(V_h)) * U_u +
                   fe::inner(cy_h0, fe::grad(V_h)) * U_v +
                   fe::inner(cx_g, fe::grad(V_u)) * U_h +
                   fe::inner(cy_g, fe::grad(V_v)) * U_h;

    // ------------------------------------------------------------------
    // Face flux: central part of the linear SWE Godunov flux.
    //
    //   F_num = (1/2) A(n) (U^- + U^+)
    //         + (1/2) |A(n)| (U^- - U^+)
    //
    // A(n) = nx*A_x + ny*A_y has 4 nonzero entries in the (h, u, v) basis:
    //     (0,1) = h0*nx   (0,2) = h0*ny   (1,0) = g*nx   (2,0) = g*ny
    //
    // Each entry yields one diag + one neigh face weak form as c_{kl}*V_k*U_l,
    // with scalar coefficient c_{kl} assembled from fe::normal, scalar
    // constants, and operator*.
    // ------------------------------------------------------------------
    auto nrm = fe::normal(m_context.fe_space);

    // n_x = n . e_x,  n_y = n . e_y  (outward normal components).
    // Both nrm and e_x/e_y have void evaluatePoly (pure coefficients);
    // inner(both-void) returns void() and evaluatePolyCoef computes the
    // dot-product sum, giving a 1x1 scalar coefficient as expected.
    const auto e_x_vec = fe::make_vec(c_1, c_0);  // e_x = [1, 0]
    const auto e_y_vec = fe::make_vec(c_0, c_1);  // e_y = [0, 1]
    auto nx = fe::inner(nrm, e_x_vec);
    auto ny = fe::inner(nrm, e_y_vec);

    // ------------------------------------------------------------------
    // Face flux: F_num = (1/2) A(n)(U^- + U^+) + (1/2)|A(n)|(U^- - U^+)
    //                    [------- central -------]  [--- dissipation ---]
    //
    // Sign convention on cell K (outward normal n):
    //   diag:  -c_{kl} * V_k * U_l          (U^- = own side)
    //   neigh: +c_{kl} * neigh(V_k) * U_l   (U^+ = neighbor side)
    //
    // Central part -- scalar coefficients c_{kl} = (1/2) A(n)_{kl},
    //   A(n) = nx*A_x + ny*A_y:
    //   (h,u) = (1/2)*h0*nx,  (h,v) = (1/2)*h0*ny
    //   (u,h) = (1/2)* g*nx,  (v,h) = (1/2)* g*ny
    const fe::FeExpressionConstant<dim> half_h0(0.5 * h0);
    const fe::FeExpressionConstant<dim> half_g(0.5 * g);
    auto c_A_01 = half_h0 * nx;  // (h, u)
    auto c_A_02 = half_h0 * ny;  // (h, v)
    auto c_A_10 = half_g * nx;   // (u, h)
    auto c_A_20 = half_g * ny;   // (v, h)

    // Dissipation coefficient alpha: rest-state limit of the nonlinear
    // path's stabCoeff() (global_rusanov, local_rusanov and local_hll all
    // reduce to stabilization_parameter*c/2 at u=0, h=h0, since the linear
    // operator IS that rest-state linearization).
    // With penalty_form "normal" and stabilization_parameter=1 the penalty
    // is exactly (1/2)|A(n)| of the linearized flux: (h,h)=c/2,
    // (u,u)=c/2*nx^2, (u,v)=(v,u)=c/2*nx*ny, (v,v)=c/2*ny^2 (block-diagonal,
    // even in n; the zero eigenvalue of A(n) on u.t leaves the tangential
    // jump undamped).
    const real_t c_wave = std::sqrt(g * h0);
    const std::string& stab_method = m_physics.stabilizationMethod();
    if (stab_method != "global_rusanov" && stab_method != "local_rusanov" &&
        stab_method != "local_hll") {
      throw std::runtime_error("Unknown stabilization_method: " + stab_method);
    }
    const real_t alpha = m_physics.stabilizationParameter() * c_wave * 0.5;
    const fe::FeExpressionConstant<dim> c_alpha(alpha);

    // Momentum penalty shape, matching the nonlinear path's penalty_form:
    //   "normal"    -- alpha*(n tensor n)[[u]], tangential jump undamped.
    //   "cartesian" -- alpha*[[u]] componentwise.
    const bool normal_form = m_physics.penaltyForm() == "normal";
    // ------------------------------------------------------------------

    // Face forms are built with fe::inner_block on the full (NFields-)
    // blocked U, V, not as products of single-field TestFunction/
    // TrialFunction slices: a block pair that never touches field index 0
    // (h) -- e.g. (u,u) or (u,v) -- lands at the wrong offset in the
    // assembled matrix when built as V_u*U_v-style products (confirmed by a
    // skew-symmetry check of M^{-1}*L on a debug mesh: spurious (u,u)/(v,v)
    // diagonal entries). inner_block is immune to this and, since it needs
    // the FunctionWrapper-based upwind-style coefficients used elsewhere in
    // this file, is only qfree-admissible through Simplexify; assembled
    // once, so this costs nothing during time-stepping. wf_face_diag/
    // wf_face_neigh differ in type between the two penalty_form branches
    // below, so each builds its own forms and calls this closure.
    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);

    auto assemble_and_run = [&](auto& wf_face_diag, auto& wf_face_neigh) {
      const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
      assemble::WeakFormIntegratorSimplexify integ(
          m_mesh, m_context.cell_manager, std::tuple(&wf_cell),
          std::tuple(&wf_face_diag, &wf_face_neigh));
      for (index_t cell_id = 0; cell_id < m_mesh.nLocEntity(Mesh::self_dim);
           ++cell_id) {
        integ.integrate(cell_id);
        const auto ii = cell_to_dof[cell_id];

        const auto local_cell = integ.getIntegral(&wf_cell);
        m_linear_operator.insertValuesBlocked(
            Eigen::Map<const Eigen::MatrixXd>(
                local_cell.data(), local_cell.rows(), local_cell.cols()),
            ii, ii);

        const auto local_face_diag = integ.getIntegral(&wf_face_diag);
        m_linear_operator.insertValuesBlocked(
            Eigen::Map<const Eigen::MatrixXd>(
                local_face_diag.data(), local_face_diag.rows(),
                local_face_diag.cols()),
            ii, ii);

        const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
        for (index_t ni = 0; ni < n_neighs; ++ni) {
          const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
          const auto iin = cell_to_dof[neigh_cell_id];
          const auto local_face_neigh = integ.getIntegral(&wf_face_neigh, ni);
          insertFaceNeighBlocked(local_face_neigh, iin, ii);
        }
      }
    };

    if (normal_form) {
      auto c_D_11 = c_alpha * nx * nx;  // (u, u)
      auto c_D_12 = c_alpha * nx * ny;  // (u, v) and (v, u) -- shared
      auto c_D_22 = c_alpha * ny * ny;  // (v, v)
      auto wf_face_diag =
          -fe::inner_block<h_test_i, u_trial_j>(c_A_01, U, V)    // (h,u)
          - fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, V)   // (h,v)
          - fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, V)   // (u,h)
          - fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, V)   // (v,h)
          - fe::inner_block<h_test_i, h_trial_j>(c_alpha, U, V)  // (h,h)
          - fe::inner_block<u_test_i, u_trial_j>(c_D_11, U, V)   // (u,u)
          - fe::inner_block<u_test_i, v_trial_j>(c_D_12, U, V)   // (u,v)
          - fe::inner_block<v_test_i, u_trial_j>(c_D_12, U, V)   // (v,u)
          - fe::inner_block<v_test_i, v_trial_j>(c_D_22, U, V);  // (v,v)
      auto wf_face_neigh =
          fe::inner_block<h_test_i, u_trial_j>(c_A_01, U, fe::neigh(V)) +
          fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, fe::neigh(V)) +
          fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, fe::neigh(V)) +
          fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, fe::neigh(V)) +
          fe::inner_block<h_test_i, h_trial_j>(c_alpha, U, fe::neigh(V)) +
          fe::inner_block<u_test_i, u_trial_j>(c_D_11, U, fe::neigh(V)) +
          fe::inner_block<u_test_i, v_trial_j>(c_D_12, U, fe::neigh(V)) +
          fe::inner_block<v_test_i, u_trial_j>(c_D_12, U, fe::neigh(V)) +
          fe::inner_block<v_test_i, v_trial_j>(c_D_22, U, fe::neigh(V));
      assemble_and_run(wf_face_diag, wf_face_neigh);
    } else {
      auto wf_face_diag =
          -fe::inner_block<h_test_i, u_trial_j>(c_A_01, U, V)     // (h,u)
          - fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, V)    // (h,v)
          - fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, V)    // (u,h)
          - fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, V)    // (v,h)
          - fe::inner_block<h_test_i, h_trial_j>(c_alpha, U, V)   // (h,h)
          - fe::inner_block<u_test_i, u_trial_j>(c_alpha, U, V)   // (u,u)
          - fe::inner_block<v_test_i, v_trial_j>(c_alpha, U, V);  // (v,v)
      auto wf_face_neigh =
          fe::inner_block<h_test_i, u_trial_j>(c_A_01, U, fe::neigh(V)) +
          fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, fe::neigh(V)) +
          fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, fe::neigh(V)) +
          fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, fe::neigh(V)) +
          fe::inner_block<h_test_i, h_trial_j>(c_alpha, U, fe::neigh(V)) +
          fe::inner_block<u_test_i, u_trial_j>(c_alpha, U, fe::neigh(V)) +
          fe::inner_block<v_test_i, v_trial_j>(c_alpha, U, fe::neigh(V));
      assemble_and_run(wf_face_diag, wf_face_neigh);
    }
  }

  // ------------------------------------------------------------------
  // Background advection: linear SWE about a constant background velocity
  // u_0 = (U0, V0). Each of the 3 fields advects with the SAME scalar
  // velocity u_0, so this is the scalar upwind advection applied to the 3
  // diagonal blocks (h,h),(u,u),(v,v):
  //   volume:   int_K (u_0 . grad V_k) U_k
  //   face diag:  -int_dK beta+ U_k V_k          beta+ = max(u_0 . n, 0)
  //   face neigh: +int_e  beta+ U_k V^neigh_k
  // Assembled only when |u_0| > 0 and accumulated (ADD) into the same
  // m_linear_operator operator; at u_0 = 0 this block is skipped, so
  // m_linear_operator is bit-for-bit the pure wave operator.
  // ------------------------------------------------------------------
  void assembleLinearAdvectionOperator() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    const auto u0 = m_physics.backgroundVelocity();
    if (u0.norm() <= 1e-14) {
      return;
    }

    // ------------------------------------------------------------------
    // Volume: int_K inner(u0, grad(phi^k_i)) * phi^k_j dK  for k = h, u, v.
    // u0 = (U0, V0) encoded as make_vec of FeExpressionConstants so
    // inner(u0_vec, grad(V_k)) exposes evaluatePoly for qfree.
    // ------------------------------------------------------------------
    fe::TestFunction<FeSpaceType, h_test_i, h_test_i + 1> V_h(
        m_context.fe_space);
    fe::TestFunction<FeSpaceType, u_test_i, u_test_i + 1> V_u(
        m_context.fe_space);
    fe::TestFunction<FeSpaceType, v_test_i, v_test_i + 1> V_v(
        m_context.fe_space);
    fe::TrialFunction<FeSpaceType, h_trial_j, h_trial_j + 1> U_h(
        m_context.fe_space);
    fe::TrialFunction<FeSpaceType, u_trial_j, u_trial_j + 1> U_u(
        m_context.fe_space);
    fe::TrialFunction<FeSpaceType, v_trial_j, v_trial_j + 1> U_v(
        m_context.fe_space);

    const fe::FeExpressionConstant<dim> c_u0x(u0[0]);
    const fe::FeExpressionConstant<dim> c_u0y(u0[1]);
    const auto u0_vec = fe::make_vec(c_u0x, c_u0y);  // [U0, V0]

    auto wf_adv_cell = fe::inner(u0_vec, fe::grad(V_h)) * U_h +
                       fe::inner(u0_vec, fe::grad(V_u)) * U_u +
                       fe::inner(u0_vec, fe::grad(V_v)) * U_v;

    // ------------------------------------------------------------------
    // Face: beta_plus = max(inner(u0, n), 0) is a FunctionWrapper; not
    // qfree-admissible. Face assembly always uses simplexify.
    // diag:  -beta_plus * V_k * U_k
    // neigh: +beta_plus * neigh(V_k) * U_k
    // ------------------------------------------------------------------
    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);
    const auto beta_plus = assemble::dg::createUpwindFlux<dim>(
        [u0](const Eigen::Vector<real_t, dim>&) { return u0; });

    auto wf_adv_face_diag =
        -fe::inner_block<h_test_i, h_trial_j>(beta_plus, U, V) -
        fe::inner_block<u_test_i, u_trial_j>(beta_plus, U, V) -
        fe::inner_block<v_test_i, v_trial_j>(beta_plus, U, V);

    auto wf_adv_face_neigh =
        fe::inner_block<h_test_i, h_trial_j>(beta_plus, U, fe::neigh(V)) +
        fe::inner_block<u_test_i, u_trial_j>(beta_plus, U, fe::neigh(V)) +
        fe::inner_block<v_test_i, v_trial_j>(beta_plus, U, fe::neigh(V));

    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();

    // Volume and face assembled in one integrator pass.
    // The face beta_plus (FunctionWrapper) is not qfree-admissible, so the
    // whole operator uses simplexify regardless of integration_type.
    auto run = [&](auto& integ) {
      for (index_t cell_id = 0; cell_id < m_mesh.nLocEntity(Mesh::self_dim);
           ++cell_id) {
        integ.integrate(cell_id);
        const auto ii = cell_to_dof[cell_id];

        const auto local_cell = integ.getIntegral(&wf_adv_cell);
        m_linear_operator.insertValuesBlocked(
            Eigen::Map<const Eigen::MatrixXd>(
                local_cell.data(), local_cell.rows(), local_cell.cols()),
            ii, ii);

        const auto local_face_diag = integ.getIntegral(&wf_adv_face_diag);
        m_linear_operator.insertValuesBlocked(
            Eigen::Map<const Eigen::MatrixXd>(
                local_face_diag.data(), local_face_diag.rows(),
                local_face_diag.cols()),
            ii, ii);

        const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
        for (index_t ni = 0; ni < n_neighs; ++ni) {
          const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
          const auto iin = cell_to_dof[neigh_cell_id];
          const auto local_face_neigh =
              integ.getIntegral(&wf_adv_face_neigh, ni);
          insertFaceNeighBlocked(local_face_neigh, iin, ii);
        }
      }
    };
    assemble::WeakFormIntegratorSimplexify integ(
        m_mesh, m_context.cell_manager, std::tuple(&wf_adv_cell),
        std::tuple(&wf_adv_face_diag, &wf_adv_face_neigh));
    run(integ);
  }

  // ------------------------------------------------------------------
  // Coriolis source: S*U = (0, f*v, -f*u)^T.
  // Weak form against test function Phi = (phi_h, phi_u, phi_v):
  //   +f * int_K v * phi_u dK   -- block (u_test, v_trial)
  //   -f * int_K u * phi_v dK   -- block (v_test, u_trial)
  // Volume-only (no face terms). Accumulated into m_linear_operator, gated on
  // f != 0. In the nonlinear path Coriolis is absorbed into the PV coupling.
  // ------------------------------------------------------------------
  void assembleLinearCoriolisOperator() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    const real_t f_cor = m_physics.coriolisParameter();
    if (std::abs(f_cor) <= 1e-14) {
      return;
    }

    // Coriolis source S(U) = (0, +f*v, -f*u)^T in weak form:
    //   +f * int_K phi^v_j * phi^u_i dK   (u-eq, block (u_test, v_trial))
    //   -f * int_K phi^u_j * phi^v_i dK   (v-eq, block (v_test, u_trial))
    // Built on the full blocked U, V: a form of single-field slices that skips
    // field 0 spans blocks [1, 3), and its local matrix would not match the
    // full-block insertion below.
    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);

    const fe::FeExpressionConstant<dim> f_coeff(f_cor);
    auto wf_coriolis = fe::inner_block<u_test_i, v_trial_j>(f_coeff, U, V) -
                       fe::inner_block<v_test_i, u_trial_j>(f_coeff, U, V);

    // Always Simplexify, independent of integration_type: see the comment
    // in assembleLinearWaveOperator's assemble_and_run for why qfree is
    // unsafe for this matrix (assembled once, so this costs nothing during
    // time-stepping).
    assemble::WeakFormIntegratorSimplexify integ(
        m_mesh, m_context.cell_manager, std::tuple(&wf_coriolis), std::tuple());
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    for (index_t cell_id = 0; cell_id < m_mesh.nLocEntity(Mesh::self_dim);
         ++cell_id) {
      integ.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];
      const auto local_cor = integ.getIntegral(&wf_coriolis);
      m_linear_operator.insertValuesBlocked(
          Eigen::Map<const Eigen::MatrixXd>(
              local_cor.data(), local_cor.rows(), local_cor.cols()),
          ii, ii);
    }
  }

  // Diagnostics for a single solution snapshot
  struct Diagnostic {
    real_t time;
    real_t l2_norm;
    real_t mass;
    std::array<real_t, NFields> l2_norm_by_field;
    std::array<real_t, NFields> mass_by_field;
    real_t mass_ratio;
    real_t decay_percent;
    real_t kinetic_energy;
    real_t potential_energy;
    real_t total_energy;
    real_t enstrophy;
    real_t potential_enstrophy;
    real_t vorticity_integral;
    real_t available_energy;
  };

  Diagnostic computeDiagnostics(
      const vulpes::la::Vector& u,
      real_t time,
      const Diagnostic* /*initial*/ = nullptr) {
    namespace fe = vulpes::fe;

    Diagnostic diag;
    diag.time = time;

    // L2 norm: sqrt(u^T * M * u)
    vulpes::la::Vector M_u(m_context.dof_handler, NFields);
    m_mass.vmult(u, M_u);
    diag.l2_norm = std::sqrt(vulpes::la::dot(u, M_u));

    // Mass diagnostic = int domain u dx.
    // Keep one generic path for all NFields by extracting scalar components
    // and integrating each one independently.
    const auto comps =
        vulpes::la::extractAllComponents<NFields>(u, m_context.dof_handler);

    using FeSpaceRef = std::remove_cvref_t<decltype(m_context.fe_space)>;
    using DofHandlerRef = std::remove_cvref_t<decltype(m_context.dof_handler)>;

    diag.mass = 0.0;
    for (std::size_t f = 0; f < NFields; ++f) {
      fe::FeExpressionFeProjection<dim, FeSpaceRef, DofHandlerRef> comp_expr(
          comps[f], m_context.fe_space, m_context.dof_handler);

      const real_t mass_f = integrateDiagnostic(comp_expr);
      diag.mass_by_field[f] = mass_f;
      diag.mass += mass_f;

      diag.l2_norm_by_field[f] =
          std::sqrt(std::max(0.0, integrateDiagnostic(comp_expr * comp_expr)));
    }

    // h is the field-0 projection (total depth): needed by kinetic energy
    // below, so build it here rather than after.
    const real_t g = m_physics.gravity();
    ProjExpr h_expr(comps[0], m_context.fe_space, m_context.dof_handler);

    // Kinetic energy. nonlinear_swe: 0.5*int(h*(u^2+v^2)), the physical
    // depth-weighted energy. linear_swe: 0.5*H*int(u^2+v^2) with the constant
    // mean depth H, matching the linear invariant 0.5*int(H|u|^2+g*eta'^2)
    // so it stays exactly conserved (using the total depth would break it).
    ProjExpr u_expr(comps[1], m_context.fe_space, m_context.dof_handler);
    ProjExpr v_expr(comps[2], m_context.fe_space, m_context.dof_handler);
    const auto speed_sq = u_expr * u_expr + v_expr * v_expr;
    if (m_physics.equationSet() == "linear_swe") {
      diag.kinetic_energy =
          0.5 * m_physics.depthConst() * integrateDiagnostic(speed_sq);
    } else {
      diag.kinetic_energy = 0.5 * integrateDiagnostic(h_expr * speed_sq);
    }

    // Potential energy: 0.5 * g * int(h^2) dx. h is total depth for both
    // equation sets (see swe_physics.hpp depthAtPoint).
    // Total energy: KE + PE
    const real_t h2_integral = integrateDiagnostic(h_expr * h_expr);
    diag.potential_energy = 0.5 * g * h2_integral;
    diag.total_energy = diag.kinetic_energy + diag.potential_energy;

    // Available energy: energy above the state of rest with the same mass.
    // The bracket, int(h^2) - (int h)^2/|Omega|, is non-negative by
    // Cauchy-Schwarz and is the potential energy in excess of a flat
    // free surface holding the same mass.
    const real_t area = m_physics.domainArea();
    diag.available_energy =
        diag.kinetic_energy +
        0.5 * g *
            (h2_integral -
             diag.mass_by_field[0] * diag.mass_by_field[0] / area);

    // Enstrophy: 0.5 * int(zeta^2) dx  (zeta = dv/dx - du/dy)
    auto zeta = computeVorticity(u);
    ProjExpr zeta_expr(zeta, m_context.fe_space, m_context.dof_handler);
    diag.enstrophy = 0.5 * integrateDiagnostic(zeta_expr * zeta_expr);

    // Potential enstrophy: 0.5 * int((zeta+f)^2 / h) dx, h total depth.
    const real_t f_cor = m_physics.coriolisParameter();

    PotEnstrophyIntegrand pot_ens_integrand{zeta_expr, h_expr, f_cor};
    diag.potential_enstrophy = 0.5 * integrateDiagnostic(pot_ens_integrand);

    diag.vorticity_integral = computeZetaIntegral(u);

    return diag;
  }

  void printDiagnostics(const std::vector<Diagnostic>& diagnostics) const {
    pcout << "\n=== Solution Diagnostics ===" << std::endl;
    pcout << std::setw(12) << "Time" << std::setw(15) << "L2 Norm"
          << std::setw(15) << "Mass (Int.)" << std::setw(15) << std::endl;

    for (const auto& diag : diagnostics) {
      pcout << std::scientific << std::setprecision(3) << std::setw(12)
            << diag.time << std::setw(15) << diag.l2_norm << std::setw(15)
            << diag.mass << std::endl;
    }
    pcout << std::endl;
  }

  // Total error u_h - u_exact (integral, by field) and evolution error
  // u_h - Proj(u_exact) (errL2 in the mass-matrix norm, by field).
  struct ErrorMetrics {
    real_t errL2 = 0.0;
    real_t errL2_integral = 0.0;
    std::array<real_t, NFields> errL2_by_field = {};
    std::array<real_t, NFields> errL2_evolution_by_field = {};
  };

  template <typename ExactComponentFn>
  ErrorMetrics computeErrors(
      const vulpes::la::Vector& u_computed,
      ExactComponentFn exact_component_fn) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    const std::size_t exact_order =
        swe_constants::referenceFunctionOrder(m_context.fe_space.order());
    const uint32_t norm_degree =
        swe_constants::errorNormQuadratureDegree(m_context.fe_space.order());

    ErrorMetrics errors;

    auto& cell_manager_nonconst =
        const_cast<CellManagerType&>(m_context.cell_manager);
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    const std::size_t n_cells =
        static_cast<std::size_t>(m_mesh.nLocEntity(Mesh::self_dim));

    // Build L2 projection of the exact solution using the full blocked mass
    // matrix m_mass directly
    //
    // For each field f, assemble scalar RHS: rhs_f[i] = int_K u_exact_f*phi_i
    // dx then merge into a blocked RHS and solve M_blocked * u_exact_proj =
    // rhs_blocked.
    fe::TestFunction<FeSpaceType> v_scalar(m_context.fe_space);
    std::vector<vulpes::la::Vector> rhs_fields;
    rhs_fields.reserve(NFields);

    for (std::size_t f = 0; f < NFields; ++f) {
      vulpes::fe::FeExpressionFunctionWrapper<dim> comp_exact_f(
          [&exact_component_fn, f](const Eigen::Vector<real_t, dim>& pt)
              -> real_t { return exact_component_fn(pt, f); },
          exact_order);
      auto wf_rhs = comp_exact_f * v_scalar;

      assemble::WeakFormIntegratorSimplexify int_rhs(
          m_mesh, cell_manager_nonconst, std::tuple(&wf_rhs), std::tuple());

      vulpes::la::Vector rhs_f(m_context.dof_handler);
      for (std::size_t cell_id = 0; cell_id < n_cells; ++cell_id) {
        int_rhs.integrate(cell_id);
        rhs_f.insertValues(int_rhs.getIntegral(&wf_rhs), cell_to_dof[cell_id]);
      }
      rhs_f.compress();
      rhs_fields.push_back(std::move(rhs_f));
    }

    const auto rhs_blocked = vulpes::la::mergeBlockedVector<NFields>(
        rhs_fields, m_context.dof_handler);

    vulpes::la::Vector u_exact_proj(m_context.dof_handler, NFields);
    vulpes::la::LinearSolver proj_solver(
        vulpes::la::LinearSolver::PrecondOnly, utilities::massMatrixPC<Mesh>());
    proj_solver.setOperators(m_mass);
    proj_solver.solve(rhs_blocked, u_exact_proj);

    // Matrix L2: ||u_h - Proj(u_exact)||_M using full blocked mass matrix.
    errors.errL2 = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_proj, m_mass);

    // Integral L2: sqrt(sum_f int (u_h_f - u_exact_f)^2 dx)
    const auto comps = vulpes::la::extractAllComponents<NFields>(
        u_computed, m_context.dof_handler);
    double sum_sq = 0.0;
    for (std::size_t f = 0; f < NFields; ++f) {
      vulpes::fe::FeExpressionFunctionWrapper<dim> comp_exact(
          [&exact_component_fn, f](const Eigen::Vector<real_t, dim>& pt)
              -> real_t { return exact_component_fn(pt, f); },
          exact_order);
      const double e = assemble::dg::computeL2Error(
          m_mesh, cell_manager_nonconst, m_context.dof_handler, comps[f],
          comp_exact, norm_degree);
      errors.errL2_by_field[f] = e;
      sum_sq += e * e;
    }
    errors.errL2_integral = std::sqrt(sum_sq);

    // Evolution error by field: sqrt(int (u_h_f - Proj(u_exact)_f)^2 dx)
    vulpes::la::Vector u_evolution(m_context.dof_handler, NFields);
    u_evolution.copy(u_computed);
    u_evolution.add(-1.0, u_exact_proj);
    const auto evolution_comps = vulpes::la::extractAllComponents<NFields>(
        u_evolution, m_context.dof_handler);
    vulpes::fe::FeExpressionFunctionWrapper<dim> zero(
        [](const Eigen::Vector<real_t, dim>&) -> real_t { return 0.0; }, 0);
    for (std::size_t f = 0; f < NFields; ++f) {
      errors.errL2_evolution_by_field[f] = assemble::dg::computeL2Error(
          m_mesh, cell_manager_nonconst, m_context.dof_handler,
          evolution_comps[f], zero, norm_degree);
    }

    return errors;
  }

  // -----------------------------------------------------------------------
  // evalRHS: compute the DG spatial operator applied to u.
  //
  // Fills rhs = L(u)  where  M dU/dt = L(U) is the semidiscrete system.
  // Convention: SETS the output vector (zeros it first, then accumulates).
  //
  // equation_set == "linear_swe" (default):
  //   rhs = (A_wave + A_adv + C) * u   via preassembled matrix (fast)
  //
  // equation_set == "nonlinear_swe":
  //   rhs = R_mass(u) + R_bern(u) + R_rot(u)  evaluated per-stage
  //   The linear preassembled matrix is NOT used; the nonlinear operators
  //   reduce to A_wave + A_adv + C in the small-amplitude limit.
  //
  // This is the RHSFunc callable expected by RK4Integrator.
  // -----------------------------------------------------------------------
  void evalRHS(
      const vulpes::la::Vector& u,
      real_t /*t*/,
      vulpes::la::Vector& rhs) const {
    rhs.zero();

    if (m_physics.equationSet() == "linear_swe") {
      // Linear SWE: single vmultAdd on the preassembled combined operator.
      m_linear_operator.vmultAdd(u, rhs, rhs);
      return;
    } else if (m_physics.equationSet() == "nonlinear_swe") {
      // Nonlinear vector-invariant SWE: single-pass residual (NL-2/3/4).
      // First call: build and cache the forms + integrator.
      // Subsequent calls: copy new field data into stable projection vectors.
      if (!m_nl_state) {
        m_nl_state = initNLState(u, true);
      } else {
        vulpes::la::extractComponent(u, 0, m_nl_state->h_vec);
        vulpes::la::extractComponent(u, 1, m_nl_state->u_vec);
        vulpes::la::extractComponent(u, 2, m_nl_state->v_vec);
        m_nl_state->refreshGhosted(
            m_physics.stabilizationMethod(),
            m_physics.vorticityReconstruction(), m_physics.crossPenalization());
      }
      reconstructZeta(*m_nl_state);
      // Each rank adds its cells' face terms of ghost cells into the ghost
      // entries, then sends them to the owners.
      auto& st = *m_nl_state;
      auto rhs_h_local = st.rhs_h.getLocalGhostedView();
      auto rhs_u_local = st.rhs_u.getLocalGhostedView();
      auto rhs_v_local = st.rhs_v.getLocalGhostedView();
      rhs_h_local.setZero();
      rhs_u_local.setZero();
      rhs_v_local.setZero();
      st.run(rhs_h_local, rhs_u_local, rhs_v_local);
      st.rhs_h.restoreLocalGhostedView();
      st.rhs_u.restoreLocalGhostedView();
      st.rhs_v.restoreLocalGhostedView();
      st.rhs_h.accumulateGhostsBegin();
      st.rhs_u.accumulateGhostsBegin();
      st.rhs_v.accumulateGhostsBegin();
      st.rhs_h.accumulateGhostsEnd();
      st.rhs_u.accumulateGhostsEnd();
      st.rhs_v.accumulateGhostsEnd();
      vulpes::la::addComponent(m_nl_state->rhs_h, rhs, 0);
      vulpes::la::addComponent(m_nl_state->rhs_u, rhs, 1);
      vulpes::la::addComponent(m_nl_state->rhs_v, rhs, 2);
    } else {
      throw std::runtime_error(
          "Unknown equation set: " + m_physics.equationSet());
    }
  }

  DGContext<Mesh>& getContext() { return m_context; }
  const DGContext<Mesh>& getContext() const { return m_context; }
  const Mesh& getMesh() const { return m_mesh; }
  vulpes::la::SparseMatrix& massMatrix() { return m_mass; }
  vulpes::la::SparseMatrix& linearOperator() { return m_linear_operator; }
  const vulpes::la::SparseMatrix& massMatrix() const { return m_mass; }
  const vulpes::la::SparseMatrix& linearOperator() const {
    return m_linear_operator;
  }
  const ShallowWaterPhysics& physics() const { return m_physics; }

  // L2 projection of vorticity zeta = d_x v - d_y u onto the scalar DG space.
  //
  // Solves: M_s * zeta = T_x * v_vel - T_y * u_vel
  //   where T_x_{ij} = int_K phi_i * d_x(phi_j) dx  (gradient on trial).
  //
  // T_x, T_y assembled as inner(e_x/y, grad(U_s))*V_s (gradient on trial),
  // so plain vmult gives the correct RHS with no IBP face terms.
  vulpes::la::Vector computeVorticity(const vulpes::la::Vector& u) {
    const auto u_vel =
        vulpes::la::extractComponent(u, m_context.dof_handler, 1);
    const auto v_vel =
        vulpes::la::extractComponent(u, m_context.dof_handler, 2);

    vulpes::la::Vector rhs(m_context.dof_handler);
    vulpes::la::Vector tmp(m_context.dof_handler);
    m_T_x.vmult(v_vel, rhs);   // rhs = T_x * v_vel
    m_T_y.vmult(u_vel, tmp);   // tmp = T_y * u_vel
    rhs.addScaled(-1.0, tmp);  // rhs = T_x * v_vel - T_y * u_vel

    vulpes::la::Vector zeta(m_context.dof_handler);
    m_scalar_solver.solve(rhs, zeta);
    return zeta;
  }

 private:
  // Domain integral with a rule of degree 1 + order: exact for polynomial
  // integrands and within the tabled triangle rules up to order 19.
  template <typename ExprType>
  real_t integrateDiagnostic(const ExprType& expr) {
    return vulpes::assemble::dg::integrateFeExpression(
        m_mesh, m_context.cell_manager, expr,
        static_cast<uint32_t>(1 + expr.computeOrder()));
  }

  // Adds a cell vector at its dofs into a local ghosted view (see
  // la::Vector::getLocalGhostedView).
  void addToLocal(
      Eigen::Map<Eigen::VectorXd>& local,
      const auto& values,
      const auto& dofs) const {
    const auto& doh = m_context.dof_handler;
    for (Eigen::Index k = 0; k < values.size(); ++k) {
      local[doh.localGhostedIndex(dofs[k])] += values.data()[k];
    }
  }

  // Insert a face-neighbour contribution into m_linear_operator one
  // (mode, mode) block pair at a time instead of one call spanning every
  // mode of the cell pair. PETSc's MatSetValuesBlocked on a MPIBAIJ matrix
  // silently corrupts a subset of entries -- a sign flip on specific
  // (row mode, col mode) pairs -- when a single call spans multiple block
  // rows/cols and the target row is off-process; per-block calls avoid it.
  // Confirmed by comparing the assembled operator to a serial run of the
  // same mesh: per-block insertion matches to roundoff, the batched call
  // does not. Local (same-rank) targets are unaffected but go through the
  // same path for simplicity -- assembly runs once, so the extra calls cost
  // nothing at runtime.
  template <typename RowViewT>
  void insertFaceNeighBlocked(
      const Eigen::MatrixXd& local_face_neigh,
      const RowViewT& iin,
      const RowViewT& ii) {
    for (index_t bi = 0; bi < iin.size(); ++bi) {
      for (index_t bj = 0; bj < ii.size(); ++bj) {
        const Eigen::MatrixXd sub = local_face_neigh.block(
            bi * NFields, bj * NFields, NFields, NFields);
        const index_t row = iin[bi];
        const index_t col = ii[bj];
        m_linear_operator.insertValuesBlocked(sub.data(), &row, &col, 1);
      }
    }
  }

  using ProjExpr =
      vulpes::fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType>;

  // Integrand for potential enstrophy: (zeta + f)^2 / h, h total depth.
  struct PotEnstrophyIntegrand {
    const ProjExpr& zeta_e;
    const ProjExpr& h_e;
    real_t f;

    vulpes::fe::UpdateFlagsType computeUpdateFlags() const {
      return zeta_e.computeUpdateFlags() | h_e.computeUpdateFlags();
    }
    bool precompute(
        const vulpes::fe::FeValues<dim>& fv,
        const vulpes::fe::CellsType<dim>& cells) const {
      return zeta_e.precompute(fv, cells) && h_e.precompute(fv, cells);
    }
    template <std::size_t J = 0, std::size_t I = 0>
    double evaluate(
        const vulpes::fe::FeValues<dim>& fv,
        std::size_t j,
        std::size_t i,
        std::size_t q) const {
      const double zeta_q = zeta_e.template evaluate<J, I>(fv, j, i, q);
      const double h_q = h_e.template evaluate<J, I>(fv, j, i, q);
      const double pv_q = zeta_q + f;
      return (h_q > swe_constants::depth_floor) ? (pv_q * pv_q / h_q) : 0.0;
    }
    std::size_t computeOrder() const {
      return zeta_e.computeOrder() + h_e.computeOrder();
    }
  };
  using ConstExpr = vulpes::fe::FeExpressionConstant<dim>;
  using CellConstExpr = vulpes::fe::FeExpressionCellConstant<dim>;
  using FacePointsExpr = vulpes::fe::FeExpressionFacePointsNeedNeigh<dim>;
  using PhiExpr = vulpes::fe::TestFunction<FeSpaceType, 0, 1>;
  using NrmExpr = vulpes::fe::FeExpressionFaceNormal<dim>;
  using GradProjExpr =
      vulpes::fe::FeGradProjectionExpr<dim, FeSpaceType, DofHandlerType>;

  // Cached integrator state for the nonlinear RHS.
  //
  // All leaf FE expressions (ProjExpr, ConstExpr, etc.) are immovable: their
  // constructors are either deleted or store const references to external
  // objects.  By keeping them as direct struct members inside NLIntegratorState
  // (which lives on the heap via unique_ptr), their addresses remain stable for
  // the lifetime of the assembly object.
  //
  // Member declaration order matters: every expression that stores a const ref
  // to a la::Vector or to another expression must be declared AFTER the thing
  // it references.
  //
  // After initNLState() builds and caches the forms + integrator in `run`, each
  // evalRHS call only needs three VecCopy calls (to update projection data) and
  // one invocation of `run` (which drives the cell loop).
  struct NLIntegratorState {
    // Updated in-place via la::Vector::copy() each stage; ProjExpr members
    // below hold const refs, valid across copy() (same PETSc Vec, new data).
    // Ghost-aware: local_hll's neighbour-cell read uses
    // toLocalGhostedEigenVector() + DofHandler::localGhostedIndex(), safe at
    // an MPI partition boundary. Own-cell-only reads (h_fe/u_fe/v_fe,
    // grad_u/grad_v) are unaffected by the ghost padding.
    vulpes::la::Vector h_vec, u_vec, v_vec;
    // Ghost-aware local-form caches, refreshed once per stage by
    // refreshGhosted(). Read directly by stabCoeff's local_rusanov/local_hll
    // lambdas; populated only when the active method needs a two-sided read.
    Eigen::VectorXd h_ghosted, u_ghosted, v_ghosted;
    // Per-face memoization for the stabilization coefficient: half_c is a
    // leaf of all six face forms, each triggering its own precompute() call,
    // so without this the faceAvg loop reran 6x per face per stage for an
    // identical result. Reset once per stage by refreshGhosted(); the
    // lambdas return the cached value when consecutive calls target the
    // same (cell_id, face_id).
    mutable bool stab_cache_valid = false;
    mutable index_t stab_cache_cell = 0;
    mutable index_t stab_cache_face = 0;
    mutable double stab_cache_val = 0.0;
    // Per-face memoization for the crossed penalty's face-average depth (see
    // faceAvgDepthCoeff): a leaf of cross_mom_coeff, itself a leaf of up to
    // 4 face forms per face per stage. Independent of stab_cache_* (distinct
    // coefficient, may be active at the same time as local_rusanov/local_hll).
    // Per-cell geometry tables kept by the integrators (see initNLState).
    bool cell_cache = false;
    mutable bool depth_avg_cache_valid = false;
    mutable index_t depth_avg_cache_cell = 0;
    mutable index_t depth_avg_cache_face = 0;
    mutable double depth_avg_cache_val = 0.0;
    // Cell coefficients of a field for the face averages (faceAvg).
    mutable Eigen::VectorXd face_coef;
    // Pre-allocated RHS workspace vectors (reused each stage), ghost-aware:
    // face terms of ghost cells are accumulated into their owners.
    vulpes::la::Vector rhs_h, rhs_u, rhs_v;
    // Reconstructed vorticity (vorticity_reconstruction != "elementwise"),
    // populated per stage by DGAssembly::reconstructZeta(). Only own-cell
    // entries are written and read (NL-4 is a volume form); the ghost entries
    // stay zero.
    vulpes::la::Vector zeta_vec;
    // Projection expressions (depend on h/u/v_vec -- declared after them).
    ProjExpr h_fe, u_fe, v_fe;
    // Constant leaf expressions.
    ConstExpr half, g_const, f_coeff;
    // Test function and face normal.
    PhiExpr phi;
    NrmExpr nrm;
    // Gradient projections (depend on u/v_vec -- declared after them).
    GradProjExpr grad_u, grad_v;
    // Reconstructed-vorticity projection (depends on zeta_vec -- declared
    // after it). Used by NL-4 in place of grad_u/grad_v when
    // vorticity_reconstruction != "elementwise".
    ProjExpr zeta_fe;
    // Stabilization cell-constant.  Built post-construction because its
    // capture of h/u/v_vec must target the final heap addresses above.
    std::unique_ptr<CellConstExpr> half_c;
    // Crossed-penalty coefficients (only built when
    // m_physics.crossPenalization() is true): alpha/g for the depth
    // equation's [[B_h]] penalty, alpha/avg(h) for the momentum equation's
    // [[F_h]] penalty. Pre-divided quotients, not separate alpha/etabar
    // values -- vulpes::fe's expression templates have no operator/, see
    // initNLState. Built post-construction alongside half_c, for the same
    // reason.
    std::unique_ptr<CellConstExpr> cross_depth_coeff;
    std::unique_ptr<CellConstExpr> cross_mom_coeff;
    // weak_curl_upwind's pointwise face trace (see curlUpwindTrace).
    // Built post-construction, only when vorticity_reconstruction ==
    // "weak_curl_upwind", for the same reason as half_c above.
    std::unique_ptr<FacePointsExpr> zeta_trace;
    // Type-erased forms holder (keeps form objects alive as long as run is
    // set).
    std::shared_ptr<void> forms_holder;
    // Cell-loop closure.  Reads updated projection data via the const refs in
    // h_fe/u_fe/v_fe and writes directly into rhs_h/u/v.
    std::function<void(
        Eigen::Map<Eigen::VectorXd>&,
        Eigen::Map<Eigen::VectorXd>&,
        Eigen::Map<Eigen::VectorXd>&)>
        run;
    // weak_curl_upwind's zeta-reconstruction forms holder + cell-loop
    // closure, built only for that option (see DGAssembly::initZetaForms).
    // zeta_run assembles the per-cell RHS of eq:weakcurl and immediately
    // applies the cached per-cell mass inverse (no global PETSc solve) --
    // see DGAssembly::reconstructZeta.
    std::shared_ptr<void> zeta_forms_holder;
    std::function<void(Eigen::Map<Eigen::VectorXd>&)> zeta_run;

    NLIntegratorState(
        const vulpes::la::Vector& h,
        const vulpes::la::Vector& u,
        const vulpes::la::Vector& v,
        const FeSpaceType& fs,
        const DofHandlerType& doh,
        double g_val,
        double f_val)
        : h_vec(vulpes::la::Vector::createGhosted(doh)),
          u_vec(vulpes::la::Vector::createGhosted(doh)),
          v_vec(vulpes::la::Vector::createGhosted(doh)),
          rhs_h(vulpes::la::Vector::createGhosted(doh)),
          rhs_u(vulpes::la::Vector::createGhosted(doh)),
          rhs_v(vulpes::la::Vector::createGhosted(doh)),
          zeta_vec(vulpes::la::Vector::createGhosted(doh)),
          h_fe(h_vec, fs, doh),
          u_fe(u_vec, fs, doh),
          v_fe(v_vec, fs, doh),
          half(0.5),
          g_const(g_val),
          f_coeff(f_val),
          phi(fs),
          nrm(),
          grad_u(u_vec, fs, doh),
          grad_v(v_vec, fs, doh),
          zeta_fe(zeta_vec, fs, doh) {
      h_vec.copy(h);
      u_vec.copy(u);
      v_vec.copy(v);
    }

    // Refresh h_vec/u_vec/v_vec's ghost padding and, if the active
    // stabilization method or vorticity reconstruction needs a two-sided
    // face read, the cached local-form snapshots
    // (h_ghosted/u_ghosted/v_ghosted) stabCoeff's local_rusanov/local_hll
    // lambdas and curlUpwindTrace read. Call once per stage, after
    // h_vec/u_vec/v_vec hold the new state -- never per face.
    void refreshGhosted(
        const std::string& stabilization_method,
        const std::string& vorticity_reconstruction,
        bool cross_penalization = false) {
      h_vec.updateGhostsBegin();
      u_vec.updateGhostsBegin();
      v_vec.updateGhostsBegin();
      h_vec.updateGhostsEnd();
      u_vec.updateGhostsEnd();
      v_vec.updateGhostsEnd();
      // Crossed penalization's cross_mom_coeff (faceAvgDepthCoeff ->
      // faceTwoSidedDepth) reads h_ghosted regardless of
      // stabilization_method -- e.g. cross_penalization=true with
      // stabilization_method="global_rusanov" would otherwise
      // leave h_ghosted empty and read out of bounds in faceAvg.
      if (stabilization_method == "local_rusanov" ||
          stabilization_method == "local_hll" || cross_penalization) {
        h_ghosted = h_vec.toLocalGhostedEigenVector();
      }
      if (stabilization_method == "local_hll" ||
          vorticity_reconstruction == "weak_curl_upwind") {
        u_ghosted = u_vec.toLocalGhostedEigenVector();
        v_ghosted = v_vec.toLocalGhostedEigenVector();
      }
      stab_cache_valid = false;
      depth_avg_cache_valid = false;
    }
  };

  // True when the integrator policy allows qfree for naturally-polynomial
  // forms (no coefficient projection needed); "simplexify_only" does not.
  bool useQfreeNoProjection() const {
    return m_physics.integrationType() == "qfree_simplexify";
  }

  static constexpr std::size_t h_trial_j = 0;
  static constexpr std::size_t u_trial_j = 1;
  static constexpr std::size_t v_trial_j = 2;
  static constexpr std::size_t h_test_i = 0;
  static constexpr std::size_t u_test_i = 1;
  static constexpr std::size_t v_test_i = 2;

  static Eigen::Matrix<real_t, 3, 3> linearSWEAplus(
      real_t g, real_t h0, real_t nx, real_t ny) {
    Eigen::Matrix<real_t, 3, 3> An;
    An.setZero();
    An(0, 1) = h0 * nx;
    An(0, 2) = h0 * ny;
    An(1, 0) = g * nx;
    An(2, 0) = g * ny;

    Eigen::EigenSolver<Eigen::Matrix<real_t, 3, 3>> eig(An);
    const auto evals = eig.eigenvalues();
    const auto evecs = eig.eigenvectors();

    Eigen::Matrix<std::complex<real_t>, 3, 3> Dplus;
    Dplus.setZero();
    for (int i = 0; i < 3; ++i) {
      const real_t lambda = evals(i).real();
      if (lambda > 0.0) {
        Dplus(i, i) = lambda;
      }
    }

    const auto Aplus_c = evecs * Dplus * evecs.inverse();
    return Aplus_c.real();
  }

  static real_t linearSWEAplusEntry(
      real_t g, real_t h0, real_t nx, real_t ny, std::size_t k, std::size_t l) {
    const auto Aplus = linearSWEAplus(g, h0, nx, ny);
    return Aplus(static_cast<Eigen::Index>(k), static_cast<Eigen::Index>(l));
  }

  // A(n) = nx*A_x + ny*A_y for linear SWE: 4 nonzero entries.
  static Eigen::Matrix<real_t, 3, 3> linearSWEA(
      real_t g, real_t h0, real_t nx, real_t ny) {
    Eigen::Matrix<real_t, 3, 3> A;
    A.setZero();
    A(0, 1) = h0 * nx;
    A(0, 2) = h0 * ny;
    A(1, 0) = g * nx;
    A(2, 0) = g * ny;
    return A;
  }

  // |A(n)| for linear SWE: R^T * diag(c, c, 0) * R with rotation R to
  // (h, u_n, u_t). 5 nonzero entries; block-diagonal between h and (u,v).
  static Eigen::Matrix<real_t, 3, 3> linearSWEAbs(
      real_t g, real_t h0, real_t nx, real_t ny) {
    const real_t c = std::sqrt(g * h0);
    Eigen::Matrix<real_t, 3, 3> Aabs;
    Aabs.setZero();
    Aabs(0, 0) = c;
    Aabs(1, 1) = c * nx * nx;
    Aabs(1, 2) = c * nx * ny;
    Aabs(2, 1) = c * nx * ny;
    Aabs(2, 2) = c * ny * ny;
    return Aabs;
  }

  // -----------------------------------------------------------------------
  // Nonlinear SWE residual helpers (equation_set == "nonlinear_swe").
  // Each method ACCUMULATES into rhs (does not zero it).
  // These correspond to the vector-invariant weak form terms; see plan
  // NL-2/3/4.
  // -----------------------------------------------------------------------

  // Recompute state->zeta_vec for vorticity_reconstruction != "elementwise".
  // No-op for "elementwise" (grad_u/grad_v are read directly by NL-4
  // instead). Call once per stage, after refreshGhosted() (weak_curl_upwind
  // needs u_ghosted/v_ghosted already refreshed).
  void reconstructZeta(NLIntegratorState& state) const {
    const std::string& vr = m_physics.vorticityReconstruction();
    if (vr == "elementwise") {
      return;
    }
    if (vr != "weak_curl_upwind") {
      throw std::runtime_error("Unknown vorticity_reconstruction: " + vr);
    }
    // own cells only: written in place, no communication
    auto zeta_local = state.zeta_vec.getLocalGhostedView();
    zeta_local.setZero();
    state.zeta_run(zeta_local);
    state.zeta_vec.restoreLocalGhostedView();
  }

  // int_Omega zeta_h dOmega, using whichever vorticity_reconstruction is
  // currently active (unlike enstrophy/potential_enstrophy, which always use
  // computeVorticity's fixed strong-form projection). Diagnostic-only, called
  // once per snapshot (not the RK stage hot path).
  real_t computeZetaIntegral(const vulpes::la::Vector& u) {
    namespace fe = vulpes::fe;
    if (m_physics.equationSet() != "nonlinear_swe") {
      return 0.0;
    }
    auto tmp_state = initNLState(u);
    if (m_physics.vorticityReconstruction() == "elementwise") {
      auto zeta_expr = fe::spatial_component<0>(tmp_state->grad_v) -
                       fe::spatial_component<1>(tmp_state->grad_u);
      return integrateDiagnostic(zeta_expr);
    }
    reconstructZeta(*tmp_state);
    return integrateDiagnostic(tmp_state->zeta_fe);
  }

  // Build and cache the nonlinear RHS integrator state.
  //
  // Called once on the first evalRHS invocation.  Constructs all weak forms
  // referencing the stable leaf expressions in NLIntegratorState, moves them
  // onto the heap, builds the integrator pointing at those stable addresses,
  // and stores a type-erased cell-loop closure in state->run.
  //
  // NL-2  h-eq:  int_K F.grad(phi) +/- 0.5*(F.n +/- half_c*h)*{phi, neigh(phi)}
  //         F = (h*u, h*v).
  // NL-3  mom:   int_K B*d_i(phi) +/- 0.5*(B*n_i +/- half_c*q_i)*{phi, neigh}
  //         B = g*h + 0.5*(u^2+v^2).
  // NL-4  mom:   volume rotation source  +/-(zeta+f)*{v,-u}*phi.
  //         zeta = d_x v - d_y u via grad_u/grad_v (GradProjExpr) when
  //         vorticity_reconstruction=="elementwise", or via zeta_fe (see
  //         reconstructZeta) otherwise.
  //
  // NL-4's absvort term is the only piece that differs between "elementwise"
  // and "weak_curl_upwind" (the latter reads the zeta_fe leaf that
  // reconstructZeta fills -- see there). finalizeNLForms below is
  // instantiated at exactly the two ZetaSource values, keeping the ~120-line
  // NL-2/3/4 form/integrator/run-closure construction written once per shape
  // rather than duplicated by hand.
  enum class ZetaSource { Elementwise, Reconstructed };

  // Face penalty in the momentum equation. Cartesian: alpha*[[u_i]], the
  // Rusanov penalty on each component. Normal: alpha*[[u.n]]*n_i, which
  // leaves the tangential velocity jump undamped and so preserves discrete
  // linear geostrophic balance for beta > 0.
  enum class PenaltyForm { Cartesian, Normal };

  // cell_cache: keep the per-cell geometry tables of the integrators, for a
  // state evaluated many times.
  std::unique_ptr<NLIntegratorState> initNLState(
      const vulpes::la::Vector& u, bool cell_cache = false) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    auto state = std::make_unique<NLIntegratorState>(
        vulpes::la::extractComponent(u, m_context.dof_handler, 0),
        vulpes::la::extractComponent(u, m_context.dof_handler, 1),
        vulpes::la::extractComponent(u, m_context.dof_handler, 2),
        m_context.fe_space, m_context.dof_handler, m_physics.gravity(),
        m_physics.coriolisParameter());

    state->cell_cache = cell_cache;
    // Populate the ghosted caches before stabCoeff() below, which builds a
    // lambda capturing references into them.
    state->refreshGhosted(
        m_physics.stabilizationMethod(), m_physics.vorticityReconstruction(),
        m_physics.crossPenalization());

    // Build half_c after h/u/v_vec (and h/u/v_ghosted) are at their final
    // heap addresses so the stabilization lambda captures stable
    // references.
    auto alpha_fn = stabCoeff(*state);
    state->half_c = std::make_unique<CellConstExpr>(alpha_fn);

    // Pre-divide alpha by g and by face-averaged depth in plain
    // std::function composition -- vulpes::fe expressions have no
    // operator/. h_floor just avoids a literal /0.0.
    if (m_physics.crossPenalization()) {
      auto depth_avg_fn = faceAvgDepthCoeff(*state);
      const double g_val = m_physics.gravity();
      constexpr double h_floor = 1e-8;

      state->cross_depth_coeff = std::make_unique<CellConstExpr>(
          [alpha_fn, g_val](
              const vulpes::fe::FeValues<dim>& fv,
              const vulpes::fe::CellsType<dim>& cells) {
            return alpha_fn(fv, cells) / g_val;
          });
      state->cross_mom_coeff = std::make_unique<CellConstExpr>(
          [alpha_fn, depth_avg_fn, h_floor](
              const vulpes::fe::FeValues<dim>& fv,
              const vulpes::fe::CellsType<dim>& cells) {
            return alpha_fn(fv, cells) /
                   std::max(depth_avg_fn(fv, cells), h_floor);
          });
    }

    // weak_curl_upwind: build the zeta-reconstruction forms + a dedicated
    // per-cell RHS-assembly closure (state->zeta_run). Genuinely separate
    // from the main NL-2/3/4 pass below: zeta must be fully known (RHS
    // assembled + per-cell mass-inverse applied, see reconstructZeta) before
    // NL-4 can consume it as a coefficient within the same stage -- a real
    // data dependency, not a structural choice.
    //
    // eq:weakcurl: (zeta_h,phi_h)_K = -(u_h,grad_perp(phi_h))_K +
    //   <phi_h, u^gamma.t>_dK, grad_perp(phi) = (-d_y(phi), d_x(phi)),
    //   t = (-n_y, n_x) (own outward normal rotated +90deg). Own-only face
    //   form (each cell reconstructs its own zeta independently) -- no
    //   neigh(phi) anywhere, so no accumulation into neighbour dofs.
    if (m_physics.vorticityReconstruction() == "weak_curl_upwind") {
      // The trace is a degree-p polynomial along each face.
      state->zeta_trace = std::make_unique<FacePointsExpr>(
          curlUpwindTrace(*state), m_context.fe_space.order());

      auto lwf_vol_zeta =
          state->u_fe * fe::spatial_component<1>(fe::grad(state->phi)) -
          state->v_fe * fe::spatial_component<0>(fe::grad(state->phi));
      auto lwf_face_zeta = (*state->zeta_trace) * state->phi;

      struct ZetaFormsHolder {
        decltype(lwf_vol_zeta) wf_vol_zeta;
        decltype(lwf_face_zeta) wf_face_zeta;
      };
      auto zforms = std::make_shared<ZetaFormsHolder>(
          std::move(lwf_vol_zeta), std::move(lwf_face_zeta));

      auto& cm_zeta = const_cast<CellManagerType&>(m_context.cell_manager);
      auto zeta_vol_forms = std::make_tuple(&zforms->wf_vol_zeta);
      auto zeta_face_forms = std::make_tuple(&zforms->wf_face_zeta);
      using ZetaIntegType = decltype(assemble::WeakFormIntegratorSimplexify(
          m_mesh, cm_zeta, zeta_vol_forms, zeta_face_forms));
      auto zeta_integ_ptr = std::make_shared<ZetaIntegType>(
          m_mesh, cm_zeta, zeta_vol_forms, zeta_face_forms);
      zeta_integ_ptr->setCellCache(cell_cache);

      state->zeta_forms_holder = zforms;
      // No global solve: apply the cached per-cell mass inverse
      // (m_mass_scalar_inv_local, from assembleScalarOperators()) directly
      // to this cell's RHS. See reconstructZeta for the caller.
      state->zeta_run = [zforms, zeta_integ_ptr,
                         this](Eigen::Map<Eigen::VectorXd>& zeta_vec) {
        auto& integ = *zeta_integ_ptr;
        const auto& c2d = m_context.dof_handler.getCellToDof();
        for (index_t cell_id = 0; cell_id < m_mesh.nLocEntity(Mesh::self_dim);
             ++cell_id) {
          integ.integrate(cell_id);
          const auto ii = c2d[cell_id];
          const Eigen::VectorXd rhs_local =
              integ.getIntegral(&zforms->wf_vol_zeta) +
              integ.getIntegral(&zforms->wf_face_zeta);
          const Eigen::VectorXd zeta_local =
              m_mass_scalar_inv_local[cell_id] * rhs_local;
          addToLocal(zeta_vec, zeta_local, ii);
        }
      };
    }

    // 2x2x2 = 8 branches written out explicitly (ZetaSource x PenaltyForm x
    // Crossed).
    const bool ew = m_physics.vorticityReconstruction() == "elementwise";
    const bool crossed = m_physics.crossPenalization();
    if (m_physics.penaltyForm() == "normal") {
      if (crossed) {
        if (ew) {
          return finalizeNLForms<
              ZetaSource::Elementwise, PenaltyForm::Normal, true>(
              std::move(state));
        }
        return finalizeNLForms<
            ZetaSource::Reconstructed, PenaltyForm::Normal, true>(
            std::move(state));
      }
      if (ew) {
        return finalizeNLForms<
            ZetaSource::Elementwise, PenaltyForm::Normal, false>(
            std::move(state));
      }
      return finalizeNLForms<
          ZetaSource::Reconstructed, PenaltyForm::Normal, false>(
          std::move(state));
    }
    if (crossed) {
      if (ew) {
        return finalizeNLForms<
            ZetaSource::Elementwise, PenaltyForm::Cartesian, true>(
            std::move(state));
      }
      return finalizeNLForms<
          ZetaSource::Reconstructed, PenaltyForm::Cartesian, true>(
          std::move(state));
    }
    if (ew) {
      return finalizeNLForms<
          ZetaSource::Elementwise, PenaltyForm::Cartesian, false>(
          std::move(state));
    }
    return finalizeNLForms<
        ZetaSource::Reconstructed, PenaltyForm::Cartesian, false>(
        std::move(state));
  }

  // NL-2/NL-3/NL-4 form construction, integrator setup, and the cell-loop
  // run closure -- split out of initNLState so the ZetaSource x PenaltyForm
  // x Crossed shapes (see initNLState's comment) are written once and
  // compiled 8 times, rather than duplicating this ~120-line block by hand.
  template <ZetaSource Source, PenaltyForm Penalty, bool Crossed>
  std::unique_ptr<NLIntegratorState> finalizeNLForms(
      std::unique_ptr<NLIntegratorState> state) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    // nx, ny: non-leaf, stored by value in forms; hold const state->nrm&
    // inside.
    auto nx = fe::spatial_component<0>(state->nrm);
    auto ny = fe::spatial_component<1>(state->nrm);

    // NL-2.
    // Local weak form variables use lwf_ prefix to avoid -Wchanges-meaning when
    // FormsHolder struct members below use the clean wf_ names.
    auto F = fe::make_vec(state->h_fe * state->u_fe, state->h_fe * state->v_fe);
    // NL-3's B, built ahead of NL-2's face terms so the depth-equation's
    // crossed penalty (pen_h below) can reference it too.
    auto B =
        state->g_const * state->h_fe +
        state->half * (state->u_fe * state->u_fe + state->v_fe * state->v_fe);

    // Depth-equation penalty: own variable [[h_fe]] (unchanged) or the cross
    // variable [[B_h]], rescaled by alpha/g (cross_depth_coeff, already a
    // pre-divided quotient -- see initNLState). Only ever multiplies, no
    // division at this point.
    auto pen_h = [&] {
      if constexpr (Crossed) {
        return (*state->cross_depth_coeff) * B;
      } else {
        return *state->half_c * state->h_fe;
      }
    }();

    // Coefficients (no test function) are fe::cached: evaluated once per
    // quadrature point rather than once per test function.
    auto lwf_vol_h = fe::inner(fe::cached(F), fe::grad(state->phi));
    auto lwf_face_dh =
        fe::cached(-(state->half * fe::inner(F, state->nrm) + pen_h)) *
        state->phi;
    auto lwf_face_nh =
        fe::cached(state->half * fe::inner(F, state->nrm) + pen_h) *
        fe::neigh(state->phi);

    auto lwf_vol_Bu =
        fe::cached(B) * fe::spatial_component<0>(fe::grad(state->phi));
    auto lwf_vol_Bv =
        fe::cached(B) * fe::spatial_component<1>(fe::grad(state->phi));
    // Momentum penalty. Every branch returns an expression, never the bare
    // u_fe/v_fe leaf: FeExpressionFeProjection is neither copyable nor
    // movable, so the lambda could not return it by value.
    // (u.n)*n_i is invariant under n -> -n, exactly like u_i, so it drops
    // into the existing own/neigh sign pattern unchanged; same for
    // (F.n)*n_i.
    //
    // Fx/Fy are direct products (h_fe*u_fe, h_fe*v_fe), not
    // fe::spatial_component<i>(F) reusing F built above:
    // fe::spatial_component<i>() on a make_vec(...) is broken once the
    // result is further combined in a sum-then-product (as the Normal case
    // below needs) and multiplied by a CellConstExpr -- causes silent,
    // non-deterministic corruption.
    auto pen_u = [&] {
      if constexpr (Crossed) {
        auto Fx = state->h_fe * state->u_fe;
        auto Fy = state->h_fe * state->v_fe;
        if constexpr (Penalty == PenaltyForm::Normal) {
          // cross + normal: (alpha/avg(h)) * (F.n) * nx.
          return (*state->cross_mom_coeff) * ((Fx * nx + Fy * ny) * nx);
        } else {
          // cross alone: (alpha/avg(h)) * F_x.
          return (*state->cross_mom_coeff) * Fx;
        }
      } else if constexpr (Penalty == PenaltyForm::Normal) {
        return *state->half_c * ((state->u_fe * nx + state->v_fe * ny) * nx);
      } else {
        return *state->half_c * state->u_fe;
      }
    }();
    auto pen_v = [&] {
      if constexpr (Crossed) {
        auto Fx = state->h_fe * state->u_fe;
        auto Fy = state->h_fe * state->v_fe;
        if constexpr (Penalty == PenaltyForm::Normal) {
          return (*state->cross_mom_coeff) * ((Fx * nx + Fy * ny) * ny);
        } else {
          return (*state->cross_mom_coeff) * Fy;
        }
      } else if constexpr (Penalty == PenaltyForm::Normal) {
        return *state->half_c * ((state->u_fe * nx + state->v_fe * ny) * ny);
      } else {
        return *state->half_c * state->v_fe;
      }
    }();

    auto lwf_face_dBu =
        fe::cached(-(state->half * B * nx + pen_u)) * state->phi;
    auto lwf_face_dBv =
        fe::cached(-(state->half * B * ny + pen_v)) * state->phi;
    auto lwf_face_nBu =
        fe::cached(state->half * B * nx + pen_u) * fe::neigh(state->phi);
    auto lwf_face_nBv =
        fe::cached(state->half * B * ny + pen_v) * fe::neigh(state->phi);

    // NL-4. zeta source is the only thing that differs between the two
    // ZetaSource instantiations: elementwise differentiation via
    // grad_u/grad_v (GradProjExpr), or the reconstructed zeta_fe leaf
    // (ProjExpr, filled per stage by reconstructZeta -- "weak_curl_upwind"
    // only, for now).
    auto absvort = [&] {
      if constexpr (Source == ZetaSource::Elementwise) {
        return (fe::spatial_component<0>(state->grad_v) -
                fe::spatial_component<1>(state->grad_u)) +
               state->f_coeff;
      } else {
        return state->zeta_fe + state->f_coeff;
      }
    }();
    auto lwf_vol_Ru = fe::cached(absvort * state->v_fe) * state->phi;
    auto lwf_vol_Rv = fe::cached(-(absvort * state->u_fe)) * state->phi;

    // Move forms onto the heap so the integrator can hold stable pointers.
    // All forms hold refs to state->* members (stable: state is on the heap).
    // Moving a form copies its internal const-ref members -- refs remain valid.
    struct FormsHolder {
      decltype(lwf_vol_h) wf_vol_h;
      decltype(lwf_vol_Bu) wf_vol_Bu;
      decltype(lwf_vol_Bv) wf_vol_Bv;
      decltype(lwf_vol_Ru) wf_vol_Ru;
      decltype(lwf_vol_Rv) wf_vol_Rv;
      decltype(lwf_face_dh) wf_face_dh;
      decltype(lwf_face_nh) wf_face_nh;
      decltype(lwf_face_dBu) wf_face_dBu;
      decltype(lwf_face_dBv) wf_face_dBv;
      decltype(lwf_face_nBu) wf_face_nBu;
      decltype(lwf_face_nBv) wf_face_nBv;
    };
    auto forms = std::make_shared<FormsHolder>(
        std::move(lwf_vol_h), std::move(lwf_vol_Bu), std::move(lwf_vol_Bv),
        std::move(lwf_vol_Ru), std::move(lwf_vol_Rv), std::move(lwf_face_dh),
        std::move(lwf_face_nh), std::move(lwf_face_dBu),
        std::move(lwf_face_dBv), std::move(lwf_face_nBu),
        std::move(lwf_face_nBv));

    // Build the integrator pointing at stable form addresses inside 'forms'.
    // Under ZetaSource::Elementwise, NL-4 uses grad_u/grad_v (GradProjExpr),
    // which is not qfree-admissible, so simplexify is used here regardless
    // of the integration_type policy. Under ZetaSource::Reconstructed every
    // leaf touched (zeta_fe, u_fe/v_fe) *is* qfree-admissible
    // (confirmed via their evaluatePoly/evaluatePolyCoef) -- a real
    // follow-up opportunity to gate this on useQfreeNoProjection() for that
    // branch, not implemented now to keep this change's surface area
    // minimal.
    //
    // WeakFormIntegratorSimplexify holds a const MeshType& member, making both
    // copy and move constructors implicitly deleted.  Allocate it directly on
    // the heap via make_shared (in-place construction, no copy/move needed).
    // std::function then captures the shared_ptr, making the lambda copyable.
    auto& cm = const_cast<CellManagerType&>(m_context.cell_manager);
    auto vol_forms = std::make_tuple(
        &forms->wf_vol_h, &forms->wf_vol_Bu, &forms->wf_vol_Bv,
        &forms->wf_vol_Ru, &forms->wf_vol_Rv);
    auto face_forms = std::make_tuple(
        &forms->wf_face_dh, &forms->wf_face_nh, &forms->wf_face_dBu,
        &forms->wf_face_dBv, &forms->wf_face_nBu, &forms->wf_face_nBv);
    using IntegType = decltype(assemble::WeakFormIntegratorSimplexify(
        m_mesh, cm, vol_forms, face_forms));
    auto integ_ptr =
        std::make_shared<IntegType>(m_mesh, cm, vol_forms, face_forms);
    integ_ptr->setCellCache(state->cell_cache);

    state->forms_holder = forms;
    state->run = [forms, integ_ptr, this](
                     Eigen::Map<Eigen::VectorXd>& rhs_h,
                     Eigen::Map<Eigen::VectorXd>& rhs_u,
                     Eigen::Map<Eigen::VectorXd>& rhs_v) {
      auto& integ = *integ_ptr;
      const auto& c2d = m_context.dof_handler.getCellToDof();
      for (index_t cell_id = 0; cell_id < m_mesh.nLocEntity(Mesh::self_dim);
           ++cell_id) {
        integ.integrate(cell_id);
        const auto ii = c2d[cell_id];

        addToLocal(rhs_h, integ.getIntegral(&forms->wf_vol_h), ii);
        addToLocal(rhs_h, integ.getIntegral(&forms->wf_face_dh), ii);
        addToLocal(rhs_u, integ.getIntegral(&forms->wf_vol_Bu), ii);
        addToLocal(rhs_u, integ.getIntegral(&forms->wf_face_dBu), ii);
        addToLocal(rhs_u, integ.getIntegral(&forms->wf_vol_Ru), ii);
        addToLocal(rhs_v, integ.getIntegral(&forms->wf_vol_Bv), ii);
        addToLocal(rhs_v, integ.getIntegral(&forms->wf_face_dBv), ii);
        addToLocal(rhs_v, integ.getIntegral(&forms->wf_vol_Rv), ii);

        const auto n_neighs =
            static_cast<index_t>(m_mesh.getDualMap()[cell_id].size());
        for (index_t ni = 0; ni < n_neighs; ++ni) {
          const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
          const auto iin = c2d[neigh_cell_id];
          addToLocal(rhs_h, integ.getIntegral(&forms->wf_face_nh, ni), iin);
          addToLocal(rhs_u, integ.getIntegral(&forms->wf_face_nBu, ni), iin);
          addToLocal(rhs_v, integ.getIntegral(&forms->wf_face_nBv, ni), iin);
        }
      }
    };

    return state;
  }

  // Returns the face stabilization coefficient function for
  // FeExpressionCellConstant. All methods are handled here (a zero
  // stabilization_parameter gives the central flux):
  //   global_rusanov: returns param * 0.5 * sqrt(g*h0)  (constant)
  //   local_rusanov:  returns param * 0.5 * sqrt(g * avg(h_own, h_neigh))
  //                   (face-varying, two-sided face means)
  //   local_hll:      returns param * |s_L*s_R| / (s_R-s_L) using face-mean
  //                   HLL signal speeds s_L=min(un_L-c_L, un_R-c_R),
  //                   s_R=max(un_L+c_L, un_R+c_R); less dissipative than
  //                   Rusanov for nonzero normal flow; reduces to
  //                   local_rusanov when u_n=0.
  using StabFn = vulpes::fe::FeExpressionCellConstant<dim>::FuncType;

  // Coefficients of a nodal field on one cell, read from ghosted data by dof
  // index into coef (returned). Shared by the two-sided ghost-aware face
  // reads (faceAvg, curlUpwindTrace).
  static const Eigen::VectorXd& cellCoefficients(
      const Eigen::VectorXd& data,
      const DofHandlerType& doh,
      const auto& dofs,
      Eigen::VectorXd& coef) {
    coef.resize(dofs.size());
    for (Eigen::Index k = 0; k < coef.size(); ++k) {
      coef[k] = data[doh.localGhostedIndex(dofs[k])];
    }
    return coef;
  }

  // Value of a field's face trace at quadrature point q from its cell
  // coefficients and FeValues' precomputed shape values.
  static double traceAt(
      const Eigen::VectorXd& coef, const auto& shape_eval, Eigen::Index q) {
    double val_q = 0.0;
    for (Eigen::Index k = 0; k < shape_eval.rows(); ++k) {
      val_q += coef[k] * shape_eval(k, q);
    }
    return val_q;
  }

  // Quadrature-weighted average of a field's face trace (traceAt).
  // Used by stabCoeff's local_rusanov/local_hll branches.
  static double faceAvg(
      const Eigen::VectorXd& coef,
      const auto& shape_eval,
      const auto& wts_ref) {
    const Eigen::Index nq = wts_ref.size();
    double sum = 0.0, wsum = 0.0;
    for (Eigen::Index q = 0; q < nq; ++q) {
      sum += traceAt(coef, shape_eval, q) * wts_ref[q];
      wsum += wts_ref[q];
    }
    return sum / wsum;
  }

  // Two-sided facewise h_L, h_R (own/neighbour traces of h via faceAvg),
  // each std::max(0.0, ...) guarded individually. Shared by stabCoeff's
  // local_rusanov/local_hll and by the crossed penalty's depth-average
  // coefficient (faceAvgDepthCoeff below).
  std::pair<double, double> faceTwoSidedDepth(
      const NLIntegratorState& state,
      const vulpes::fe::FeValues<dim>& fv) const {
    const auto& h_data = state.h_ghosted;
    const auto& doh_ref = m_context.dof_handler;
    const auto dofs_L = doh_ref.getCellToDof()[fv.getCellId()];
    const double h_L = std::max(
        0.0, faceAvg(
                 cellCoefficients(h_data, doh_ref, dofs_L, state.face_coef),
                 fv.getShapeEval(), fv.weightsRef()));
    double h_R = h_L;
    if (fv.hasFaceNeigh()) {
      const auto& fv_n = fv.neighValues();
      const auto dofs_R = doh_ref.getCellToDof()[fv_n.getCellId()];
      h_R = std::max(
          0.0, faceAvg(
                   cellCoefficients(h_data, doh_ref, dofs_R, state.face_coef),
                   fv_n.getShapeEval(), fv_n.weightsRef()));
    }
    return {h_L, h_R};
  }

  // Takes the whole state (const ref; cache fields are `mutable`) so
  // local_rusanov/local_hll can reach state.stab_cache_* as well as
  // h/u/v_ghosted. Never call Vector::toLocalGhostedEigenVector() here --
  // it copies, and doing it per face costs O(local dof count) per face.
  StabFn stabCoeff(const NLIntegratorState& state) const {
    const std::string& method = m_physics.stabilizationMethod();
    const real_t param = m_physics.stabilizationParameter();

    if (method == "global_rusanov") {
      const real_t c_half = 0.5 * param * m_physics.waveSpeed();
      return [c_half](
                 const vulpes::fe::FeValues<dim>&,
                 const vulpes::fe::CellsType<dim>&) { return c_half; };
    }
    if (method == "local_rusanov") {
      const real_t g_val = m_physics.gravity();
      const real_t half_p = 0.5 * param;
      return [&state, g_val, half_p, this](
                 const vulpes::fe::FeValues<dim>& fv,
                 const vulpes::fe::CellsType<dim>&) -> double {
        // eq:rusanov: alpha = (beta/2)*sqrt(g*avg(h)), avg(h) two-sided.
        if (state.stab_cache_valid && state.stab_cache_cell == fv.getCellId() &&
            state.stab_cache_face == fv.getFaceId()) {
          return state.stab_cache_val;
        }

        const auto [h_L, h_R] = faceTwoSidedDepth(state, fv);

        const double result = half_p * std::sqrt(g_val * (0.5 * (h_L + h_R)));
        state.stab_cache_valid = true;
        state.stab_cache_cell = fv.getCellId();
        state.stab_cache_face = fv.getFaceId();
        state.stab_cache_val = result;
        return result;
      };
    }
    if (method == "local_hll") {
      const auto& u_data = state.u_ghosted;
      const auto& v_data = state.v_ghosted;
      const auto& doh_ref = m_context.dof_handler;
      const real_t g_val = m_physics.gravity();
      return [&state, &u_data, &v_data, &doh_ref, g_val, param, this](
                 const vulpes::fe::FeValues<dim>& fv,
                 const vulpes::fe::CellsType<dim>&) -> double {
        // Ghost-aware indexing (A2): safe across an MPI partition boundary.
        if (state.stab_cache_valid && state.stab_cache_cell == fv.getCellId() &&
            state.stab_cache_face == fv.getFaceId()) {
          return state.stab_cache_val;
        }

        const auto [h_L, h_R] = faceTwoSidedDepth(state, fv);
        const auto dofs_L = doh_ref.getCellToDof()[fv.getCellId()];
        const auto& shape_L = fv.getShapeEval();
        const auto& wref_L = fv.weightsRef();
        auto& coef = state.face_coef;
        const double u_L = faceAvg(
            cellCoefficients(u_data, doh_ref, dofs_L, coef), shape_L, wref_L);
        const double v_L = faceAvg(
            cellCoefficients(v_data, doh_ref, dofs_L, coef), shape_L, wref_L);

        double u_R = u_L, v_R = v_L;
        if (fv.hasFaceNeigh()) {
          const auto& fv_n = fv.neighValues();
          const auto dofs_R = doh_ref.getCellToDof()[fv_n.getCellId()];
          const auto& shape_R = fv_n.getShapeEval();
          const auto& wref_R = fv_n.weightsRef();
          u_R = faceAvg(
              cellCoefficients(u_data, doh_ref, dofs_R, coef), shape_R, wref_R);
          v_R = faceAvg(
              cellCoefficients(v_data, doh_ref, dofs_R, coef), shape_R, wref_R);
        }

        const auto& nrm = fv.getFaceNormal();
        const double c_L = std::sqrt(g_val * h_L);
        const double c_R = std::sqrt(g_val * h_R);
        const double un_L = u_L * nrm[0] + v_L * nrm[1];
        const double un_R = u_R * nrm[0] + v_R * nrm[1];

        const double s_L = std::min(un_L - c_L, un_R - c_R);
        const double s_R = std::max(un_L + c_L, un_R + c_R);
        const double result =
            (s_R <= s_L) ? 0.0 : param * std::abs(s_L * s_R) / (s_R - s_L);
        state.stab_cache_valid = true;
        state.stab_cache_cell = fv.getCellId();
        state.stab_cache_face = fv.getFaceId();
        state.stab_cache_val = result;
        return result;
      };
    }
    throw std::runtime_error("Unknown stabilization_method: " + method);
  }

  // Face-average-depth coefficient, same closure shape as stabCoeff()'s
  // return value (called once in initNLState() to build a reusable
  // closure, not per-face directly). Only used by the crossed penalty's
  // coefficients (cross_depth_coeff/cross_mom_coeff below); local_rusanov
  // and local_hll call faceTwoSidedDepth directly since they don't need
  // this as a standalone closure. Cached per (cell,face) in
  // state.depth_avg_cache_* -- see NLIntegratorState::refreshGhosted.
  StabFn faceAvgDepthCoeff(const NLIntegratorState& state) const {
    return [&state, this](
               const vulpes::fe::FeValues<dim>& fv,
               const vulpes::fe::CellsType<dim>&) -> double {
      if (state.depth_avg_cache_valid &&
          state.depth_avg_cache_cell == fv.getCellId() &&
          state.depth_avg_cache_face == fv.getFaceId()) {
        return state.depth_avg_cache_val;
      }
      const auto [h_L, h_R] = faceTwoSidedDepth(state, fv);
      const double result = 0.5 * (h_L + h_R);
      state.depth_avg_cache_valid = true;
      state.depth_avg_cache_cell = fv.getCellId();
      state.depth_avg_cache_face = fv.getFaceId();
      state.depth_avg_cache_val = result;
      return result;
    };
  }

  // weak_curl_upwind's numerical trace u^gamma.t at each face quadrature
  // point: u^gamma = avg(u_h) + (gamma/2)*s*[[u_h]], [[u_h]] = own - neighbour,
  // t = (-n_y, n_x) the own tangent. The per-face sign s = sign(avg(u_h).n)
  // uses face-averaged velocities, so both sides of a face pick the same
  // upwind side and the trace is single-valued. Neighbour values come from
  // ghosted data at the same physical points (fv.neighValues()); without a
  // neighbour the trace is the own one.
  typename FacePointsExpr::FuncType curlUpwindTrace(
      const NLIntegratorState& state) const {
    const auto& u_data = state.u_ghosted;
    const auto& v_data = state.v_ghosted;
    const auto& doh_ref = m_context.dof_handler;
    const double gamma = m_physics.vorticityUpwindStrength();
    // Per-point neighbour u.t and cell coefficients, reused across faces.
    std::vector<double> ut_neigh;
    Eigen::VectorXd cu_L, cv_L, cu_R, cv_R;
    return
        [&u_data, &v_data, &doh_ref, gamma, ut_neigh, cu_L, cv_L, cu_R, cv_R](
            const vulpes::fe::FeValues<dim>& fv,
            const vulpes::fe::CellsType<dim>&,
            std::vector<double>& ut) mutable {
          const auto& nrm = fv.getFaceNormal();
          const auto& wref = fv.weightsRef();
          const Eigen::Index nq = wref.size();
          ut_neigh.resize(nq);
          const auto& fv_n = fv.hasFaceNeigh() ? fv.neighValues() : fv;
          const auto dofs_L = doh_ref.getCellToDof()[fv.getCellId()];
          const auto dofs_R = doh_ref.getCellToDof()[fv_n.getCellId()];
          const auto& shape_L = fv.getShapeEval();
          const auto& shape_R = fv_n.getShapeEval();

          cellCoefficients(u_data, doh_ref, dofs_L, cu_L);
          cellCoefficients(v_data, doh_ref, dofs_L, cv_L);
          cellCoefficients(u_data, doh_ref, dofs_R, cu_R);
          cellCoefficients(v_data, doh_ref, dofs_R, cv_R);
          double u_L = 0.0, v_L = 0.0, u_R = 0.0, v_R = 0.0, wsum = 0.0;
          for (Eigen::Index q = 0; q < nq; ++q) {
            const double uq_L = traceAt(cu_L, shape_L, q);
            const double vq_L = traceAt(cv_L, shape_L, q);
            const double uq_R = traceAt(cu_R, shape_R, q);
            const double vq_R = traceAt(cv_R, shape_R, q);
            ut[q] = -uq_L * nrm[1] + vq_L * nrm[0];
            ut_neigh[q] = -uq_R * nrm[1] + vq_R * nrm[0];
            u_L += uq_L * wref[q];
            v_L += vq_L * wref[q];
            u_R += uq_R * wref[q];
            v_R += vq_R * wref[q];
            wsum += wref[q];
          }
          u_L /= wsum;
          v_L /= wsum;
          u_R /= wsum;
          v_R /= wsum;

          const double un_avg =
              0.5 * (u_L + u_R) * nrm[0] + 0.5 * (v_L + v_R) * nrm[1];
          // An exact tie (un_avg == 0) is seen by both sides; break it on cell
          // id, which is not flipped between the two visits.
          bool own_is_upwind = un_avg > 0.0;
          if (un_avg == 0.0) {
            own_is_upwind = !fv.hasFaceNeigh() ||
                            fv.getCellId() <= fv.neighValues().getCellId();
          }
          const double s = own_is_upwind ? 1.0 : -1.0;
          const double c_own = 0.5 * (1.0 + gamma * s);
          const double c_neigh = 0.5 * (1.0 - gamma * s);
          for (Eigen::Index q = 0; q < nq; ++q) {
            ut[q] = c_own * ut[q] + c_neigh * ut_neigh[q];
          }
        };
  }

  const Mesh& m_mesh;
  DGContext<Mesh> m_context;
  const ShallowWaterPhysics& m_physics;
  vulpes::la::SparseMatrix m_mass;
  vulpes::la::SparseMatrix m_linear_operator;
  vulpes::la::SparseMatrix m_T_x;
  vulpes::la::SparseMatrix m_T_y;
  vulpes::la::SparseMatrix m_mass_scalar;
  vulpes::la::LinearSolver m_scalar_solver;
  // Per-cell inverse of M_s's cell-K diagonal block (see
  // assembleScalarOperators()), used by weak_curl_upwind's per-stage zeta
  // reconstruction (see initNLState's zeta_run). Computed once; static for
  // the whole run since it depends only on mesh geometry.
  std::vector<Eigen::MatrixXd> m_mass_scalar_inv_local;
  mutable std::unique_ptr<NLIntegratorState> m_nl_state;

  // Print the first n_print_cells block-rows and columns of a matrix,
  // with field labels (h/u/v) and cell indices for easy inspection.
  static void printSubblock(
      const vulpes::la::SparseMatrix& mat,
      const std::string& label,
      int n_print_cells = 3) {
    const auto dense = mat.toEigenDense();
    const int n = std::min<int>(
        static_cast<int>(dense.rows()),
        static_cast<int>(NFields) * n_print_cells);
    const char* fn[] = {"h", "u", "v"};
    pcout << "\n=== " << label << ": first " << n << " rows x " << n
          << " cols ===\n";
    pcout << std::setw(18) << "";
    for (int j = 0; j < n; ++j) {
      pcout << std::setw(9)
            << (std::to_string(j) + "[" + fn[j % NFields] + "]");
    }
    pcout << "\n";
    for (int i = 0; i < n; ++i) {
      const std::string lbl =
          "row" + std::to_string(i) + "[" + fn[i % NFields] + ",c" +
          std::to_string(i / static_cast<int>(NFields)) + "]:";
      pcout << std::setw(18) << lbl;
      for (int j = 0; j < n; ++j) {
        pcout << std::fixed << std::setprecision(3) << std::setw(9)
              << dense(i, j);
      }
      pcout << "\n";
    }
    pcout << "\n";
  }
};

}  // namespace shallow_water_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_DG_ASSEMBLY_HPP_
