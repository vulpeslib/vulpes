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
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/la/vector_block_utils.hpp"

namespace shallow_water_example {

using index_t = int32_t;
using MeshType = vulpes::geometry::Mesh2D<real_t, index_t>;
using FeSpaceType = vulpes::fe::FeSpaceModalLegendreDQ<dim>;
using CellManagerType = vulpes::assemble::CellManager<MeshType, FeSpaceType>;
using DofHandlerType = vulpes::dofs::DofHandler<MeshType>;

// Container for DG objects that are shared across assembly and diagnostics.
struct DGContext {
  FeSpaceType fe_space;
  CellManagerType cell_manager;
  DofHandlerType dof_handler;

  explicit DGContext(const MeshType& mesh, std::size_t order)
      : fe_space(order), cell_manager(mesh, fe_space), dof_handler(mesh) {
    dof_handler.distributeDofs(fe_space);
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
class DGAssembly {
 public:
  DGAssembly(
      const MeshType& mesh,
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
    std::cout << "[integration] policy: " << m_physics.integrationType()
              << (useQfreeNoProjection()
                      ? " (mass matrices via qfree; other forms via simplexify)"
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
      for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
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
  // Assembled via the trial-gradient overload of grad_contr_block:
  //   grad_contr_block<0,0>(e_x, V_s, grad(U_s))
  //   --> int_K V_s[0] * (e_x . grad(U_s[0])) dx = int_K phi_i*d_x(phi_j) dx
  //
  // computeVorticity solves: M_s * zeta = T_x * v_vel - T_y * u_vel
  //   using plain vmult.
  //
  // ------------------------------------------------------------------
  void assembleScalarOperators() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    const auto e_x_const = makeVecConst(1.0, 0.0);
    const auto e_y_const = makeVecConst(0.0, 1.0);

    fe::TrialFunction<FeSpaceType, 0, 1> U_s(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, 1> V_s(m_context.fe_space);
    auto wf_tx = fe::grad_contr_block<0, 0>(e_x_const, V_s, fe::grad(U_s));
    auto wf_ty = fe::grad_contr_block<0, 0>(e_y_const, V_s, fe::grad(U_s));
    auto wf_ms = fe::inner(U_s, V_s);

    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();

    // T_x, T_y use grad_contr_block, which is not qfree-admissible
    // (evaluatePoly returns void); they always use simplexify.
    assemble::WeakFormIntegratorSimplexify int_grad(
        m_mesh, m_context.cell_manager, std::tuple(&wf_tx, &wf_ty));
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_grad.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];
      m_T_x.insertValuesBlocked(int_grad.getIntegral(&wf_tx), ii, ii);
      m_T_y.insertValuesBlocked(int_grad.getIntegral(&wf_ty), ii, ii);
    }
    m_T_x.compress();
    m_T_y.compress();

    // Scalar mass M_s = int_K phi_i phi_j is a pure polynomial bilinear form;
    // assemble it in its own loop so it can use qfree (no projection overhead).
    auto run_ms = [&](auto& integ) {
      for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
        integ.integrate(cell_id);
        const auto ii = cell_to_dof[cell_id];
        m_mass_scalar.insertValuesBlocked(integ.getIntegral(&wf_ms), ii, ii);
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

    m_scalar_solver.setType(vulpes::la::LinearSolver::PrecondOnly);
    m_scalar_solver.setPreconditioner(vulpes::la::LinearSolver::LU);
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

    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);

    const auto cx_h0 = makeVecConst(h0, 0.0);
    const auto cy_h0 = makeVecConst(0.0, h0);
    const auto cx_g = makeVecConst(g, 0.0);
    const auto cy_g = makeVecConst(0.0, g);

    // ------------------------------------------------------------------
    // Volume terms: int_K (A_x d/dx V + A_y d/dy V) . U dK
    // 4 nonzero blocks of the SWE flux Jacobians A_x, A_y:
    //   (h, u): [h0, 0] . grad(h_test)   (h, v): [0, h0] . grad(h_test)
    //   (u, h): [g,  0] . grad(u_test)   (v, h): [0,  g] . grad(v_test)
    // ------------------------------------------------------------------
    auto wf_cell =
        fe::grad_contr_block<h_test_i, u_trial_j>(cx_h0, fe::grad(V), U) +
        fe::grad_contr_block<h_test_i, v_trial_j>(cy_h0, fe::grad(V), U) +
        fe::grad_contr_block<u_test_i, h_trial_j>(cx_g, fe::grad(V), U) +
        fe::grad_contr_block<v_test_i, h_trial_j>(cy_g, fe::grad(V), U);

    // ------------------------------------------------------------------
    // Face flux: central part of the linear SWE Godunov flux.
    //
    //   F_num = (1/2) A(n) (U^- + U^+)
    //         + (1/2) |A(n)| (U^- - U^+)
    //
    // A(n) = nx*A_x + ny*A_y has 4 nonzero entries in the (h, u, v) basis:
    //     (0,1) = h0*nx   (0,2) = h0*ny   (1,0) = g*nx   (2,0) = g*ny
    //
    // Each entry yields one diag + one neigh face weak form, built via
    // fe::inner_block<k,l> with a scalar coefficient assembled from
    // fe::normal, scalar constants, and operator*. No new framework code.
    // ------------------------------------------------------------------
    auto nrm = fe::normal(m_context.fe_space);

    const auto e_x_const = makeVecConst(1.0, 0.0);
    const auto e_y_const = makeVecConst(0.0, 1.0);

    auto nx = fe::inner(nrm, e_x_const);
    auto ny = fe::inner(nrm, e_y_const);

    // ------------------------------------------------------------------
    // Godunov numerical flux:
    //   F_num = (1/2) A(n) (U^- + U^+)  +  (1/2) |A(n)| (U^- - U^+)
    //           [----  central  ----]        [---- dissipation ----]
    //
    // Sign convention for the weak form on cell K with outward normal n:
    //   diag:  -coeff * inner_block<k,l>(U, V)         (U^- side, own col)
    //   neigh: +coeff * inner_block<k,l>(U, neigh(V))  (U^+ side, neigh col)
    //
    // Central -- 4 nonzero entries of
    //    A(n) = [0, h0*nx, h0*ny; g*nx, 0, 0; g*ny, 0, 0]:
    const fe::FeExpressionConstant<dim> half_h0(0.5 * h0);
    const fe::FeExpressionConstant<dim> half_g(0.5 * g);
    auto c_A_01 = half_h0 * nx;  // (h, u)
    auto c_A_02 = half_h0 * ny;  // (h, v)
    auto c_A_10 = half_g * nx;   // (u, h)
    auto c_A_20 = half_g * ny;   // (v, h)

    // Dissipation -- 5 nonzero entries of |A(n)| (block-diagonal, even in n):
    //   (0,0) = c          (1,1) = c*nx^2
    //   (1,2) = c*nx*ny    (2,1) = c*nx*ny   (shared coefficient)
    //   (2,2) = c*ny^2
    const real_t c_wave = std::sqrt(g * h0);
    const fe::FeExpressionConstant<dim> half_c(0.5 * c_wave);
    auto c_D_11 = half_c * nx * nx;  // (u, u)
    auto c_D_12 = half_c * nx * ny;  // (u, v) and (v, u) -- shared
    auto c_D_22 = half_c * ny * ny;  // (v, v)
    // ------------------------------------------------------------------

    auto wf_face_diag =
        -fe::inner_block<h_test_i, u_trial_j>(c_A_01, U, V)  // central
        - fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, V) -
        fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, V) -
        fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, V) -
        fe::inner_block<h_test_i, h_trial_j>(half_c, U, V)  // dissipation
        - fe::inner_block<u_test_i, u_trial_j>(c_D_11, U, V) -
        fe::inner_block<u_test_i, v_trial_j>(c_D_12, U, V) -
        fe::inner_block<v_test_i, u_trial_j>(c_D_12, U, V) -
        fe::inner_block<v_test_i, v_trial_j>(c_D_22, U, V);

    auto wf_face_neigh =
        fe::inner_block<h_test_i, u_trial_j>(
            c_A_01, U, fe::neigh(V))  // central
        + fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, fe::neigh(V)) +
        fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, fe::neigh(V)) +
        fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, fe::neigh(V)) +
        fe::inner_block<h_test_i, h_trial_j>(
            half_c, U, fe::neigh(V))  // dissipation
        + fe::inner_block<u_test_i, u_trial_j>(c_D_11, U, fe::neigh(V)) +
        fe::inner_block<u_test_i, v_trial_j>(c_D_12, U, fe::neigh(V)) +
        fe::inner_block<v_test_i, u_trial_j>(c_D_12, U, fe::neigh(V)) +
        fe::inner_block<v_test_i, v_trial_j>(c_D_22, U, fe::neigh(V));

    assemble::WeakFormIntegratorSimplexify int_smplx_swe(
        m_mesh, m_context.cell_manager, std::tuple(&wf_cell),
        std::tuple(&wf_face_diag, &wf_face_neigh));

    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_swe.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];

      const auto local_cell = int_smplx_swe.getIntegral(&wf_cell);
      m_linear_operator.insertValuesBlocked(
          Eigen::Map<const Eigen::MatrixXd>(
              local_cell.data(), local_cell.rows(), local_cell.cols()),
          ii, ii);

      const auto local_face_diag = int_smplx_swe.getIntegral(&wf_face_diag);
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
            int_smplx_swe.getIntegral(&wf_face_neigh, ni);
        m_linear_operator.insertValuesBlocked(
            Eigen::Map<const Eigen::MatrixXd>(
                local_face_neigh.data(), local_face_neigh.rows(),
                local_face_neigh.cols()),
            iin, ii);
      }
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

    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);

    const auto u0_vec = makeVecConst(u0[0], u0[1]);
    const auto beta_plus = assemble::dg::createUpwindFlux<dim>(
        [u0](const Eigen::Vector<real_t, dim>&) { return u0; });

    auto wf_adv_cell =
        fe::grad_contr_block<h_test_i, h_trial_j>(u0_vec, fe::grad(V), U) +
        fe::grad_contr_block<u_test_i, u_trial_j>(u0_vec, fe::grad(V), U) +
        fe::grad_contr_block<v_test_i, v_trial_j>(u0_vec, fe::grad(V), U);

    auto wf_adv_face_diag =
        -fe::inner_block<h_test_i, h_trial_j>(beta_plus, U, V) -
        fe::inner_block<u_test_i, u_trial_j>(beta_plus, U, V) -
        fe::inner_block<v_test_i, v_trial_j>(beta_plus, U, V);

    auto wf_adv_face_neigh =
        fe::inner_block<h_test_i, h_trial_j>(beta_plus, U, fe::neigh(V)) +
        fe::inner_block<u_test_i, u_trial_j>(beta_plus, U, fe::neigh(V)) +
        fe::inner_block<v_test_i, v_trial_j>(beta_plus, U, fe::neigh(V));

    assemble::WeakFormIntegratorSimplexify int_smplx_adv(
        m_mesh, m_context.cell_manager, std::tuple(&wf_adv_cell),
        std::tuple(&wf_adv_face_diag, &wf_adv_face_neigh));

    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_adv.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];

      const auto local_cell = int_smplx_adv.getIntegral(&wf_adv_cell);
      m_linear_operator.insertValuesBlocked(
          Eigen::Map<const Eigen::MatrixXd>(
              local_cell.data(), local_cell.rows(), local_cell.cols()),
          ii, ii);

      const auto local_face_diag = int_smplx_adv.getIntegral(&wf_adv_face_diag);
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
            int_smplx_adv.getIntegral(&wf_adv_face_neigh, ni);
        m_linear_operator.insertValuesBlocked(
            Eigen::Map<const Eigen::MatrixXd>(
                local_face_neigh.data(), local_face_neigh.rows(),
                local_face_neigh.cols()),
            iin, ii);
      }
    }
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

    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);

    const fe::FeExpressionConstant<dim> f_coeff(f_cor);
    auto wf_coriolis = fe::inner_block<u_test_i, v_trial_j>(f_coeff, U, V) -
                       fe::inner_block<v_test_i, u_trial_j>(f_coeff, U, V);

    assemble::WeakFormIntegratorSimplexify int_smplx_cor(
        m_mesh, m_context.cell_manager, std::tuple(&wf_coriolis), std::tuple());

    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_cor.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];
      const auto local_cor = int_smplx_cor.getIntegral(&wf_coriolis);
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
  };

  Diagnostic computeDiagnostics(
      const vulpes::la::Vector& u,
      real_t time,
      const Diagnostic* /*initial*/ = nullptr) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    Diagnostic diag;
    diag.time = time;

    // L2 norm: sqrt(u^T * M * u)
    vulpes::la::Vector M_u(m_context.dof_handler, NFields);
    m_mass.vmult(u, M_u);
    diag.l2_norm = std::sqrt(vulpes::la::dot(u, M_u));

    // Mass diagnostic = int domain u dx.
    // Keep one generic path for all NFields by extracting scalar components
    // and integrating each one independently.
    auto& cell_manager_nonconst =
        const_cast<CellManagerType&>(m_context.cell_manager);
    const auto comps =
        vulpes::la::extractAllComponents<NFields>(u, m_context.dof_handler);

    using FeSpaceRef = std::remove_cvref_t<decltype(m_context.fe_space)>;
    using DofHandlerRef = std::remove_cvref_t<decltype(m_context.dof_handler)>;

    diag.mass = 0.0;
    for (std::size_t f = 0; f < NFields; ++f) {
      fe::FeExpressionFeProjection<dim, FeSpaceRef, DofHandlerRef> comp_expr(
          comps[f], m_context.fe_space, m_context.dof_handler);

      const real_t mass_f = assemble::dg::integrateFeExpression(
          m_mesh, cell_manager_nonconst, comp_expr);
      diag.mass_by_field[f] = mass_f;
      diag.mass += mass_f;

      vulpes::fe::FeExpressionFunctionWrapper<dim> zero_expr(
          [](const Eigen::Vector<real_t, dim>&) { return 0.0; }, 0);
      diag.l2_norm_by_field[f] = assemble::dg::computeL2Error(
          m_mesh, cell_manager_nonconst, m_context.dof_handler, comps[f],
          zero_expr);
    }

    return diag;
  }

  void printDiagnostics(const std::vector<Diagnostic>& diagnostics) const {
    std::cout << "\n=== Solution Diagnostics ===" << std::endl;
    std::cout << std::setw(12) << "Time" << std::setw(15) << "L2 Norm"
              << std::setw(15) << "Mass (Int.)" << std::setw(15) << std::endl;

    for (const auto& diag : diagnostics) {
      std::cout << std::scientific << std::setprecision(3) << std::setw(12)
                << diag.time << std::setw(15) << diag.l2_norm << std::setw(15)
                << diag.mass << std::endl;
    }
    std::cout << std::endl;
  }

  // Error computation structure
  struct ErrorMetrics {
    real_t errL2;
    real_t errL2_integral;
  };

  template <typename ExactComponentFn>
  ErrorMetrics computeErrors(
      const vulpes::la::Vector& u_computed,
      ExactComponentFn exact_component_fn) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    ErrorMetrics errors;

    auto& cell_manager_nonconst =
        const_cast<CellManagerType&>(m_context.cell_manager);
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    const std::size_t n_cells = static_cast<std::size_t>(m_mesh.numCells());

    // Build L2 projection of the exact solution using the full blocked mass
    // matrix m_mass directly
    //
    // For each field f, assemble scalar RHS: rhs_f[i] = int_K u_exact_f*phi_i
    // dx then merge into a blocked RHS and solve M_blocked * u_proj =
    // rhs_blocked.
    fe::TestFunction<FeSpaceType> v_scalar(m_context.fe_space);
    std::vector<vulpes::la::Vector> rhs_fields;
    rhs_fields.reserve(NFields);

    for (std::size_t f = 0; f < NFields; ++f) {
      vulpes::fe::FeExpressionFunctionWrapper<dim> comp_exact_f(
          [&exact_component_fn, f](const Eigen::Vector<real_t, dim>& pt)
              -> real_t { return exact_component_fn(pt, f); },
          0);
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
        vulpes::la::LinearSolver::PrecondOnly, vulpes::la::LinearSolver::LU);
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
          0);
      const double e = assemble::dg::computeL2Error(
          m_mesh, cell_manager_nonconst, m_context.dof_handler, comps[f],
          comp_exact);
      sum_sq += e * e;
    }
    errors.errL2_integral = std::sqrt(sum_sq);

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
      const NLProjections proj(u, m_context);
      evalRHSNonlinear(proj, rhs);
    } else {
      throw std::runtime_error(
          "Unknown equation set: " + m_physics.equationSet());
    }
  }

  DGContext& getContext() { return m_context; }
  const DGContext& getContext() const { return m_context; }
  const MeshType& getMesh() const { return m_mesh; }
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
  // The trial-gradient form is assembled directly via grad_contr_block with
  // grad on U, so plain vmult gives the correct RHS with no IBP face terms.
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
  using VecExpr = vulpes::fe::FeExpressionFunctionWrapper<dim, dim>;
  using ProjExpr =
      vulpes::fe::FeExpressionFeProjection<dim, FeSpaceType, DofHandlerType>;

  // Shared per-RK-stage projections for the nonlinear RHS helpers.
  // Vector members must be declared before ProjExpr members: ProjExpr stores
  // a const reference to the vector, so the vector must outlive it.
  struct NLProjections {
    vulpes::la::Vector h_vec, u_vec, v_vec;
    ProjExpr h_proj, u_proj, v_proj;

    NLProjections(const vulpes::la::Vector& u, const DGContext& ctx)
        : h_vec(vulpes::la::extractComponent(u, ctx.dof_handler, 0)),
          u_vec(vulpes::la::extractComponent(u, ctx.dof_handler, 1)),
          v_vec(vulpes::la::extractComponent(u, ctx.dof_handler, 2)),
          h_proj(h_vec, ctx.fe_space, ctx.dof_handler),
          u_proj(u_vec, ctx.fe_space, ctx.dof_handler),
          v_proj(v_vec, ctx.fe_space, ctx.dof_handler) {}
  };

  // True when the integrator policy allows qfree for naturally-polynomial
  // forms (no coefficient projection needed). Both "qfree_simplexify" and
  // "qfree_only" enable these; "simplexify_only" does not. Forms that would
  // require a coefficient projection are gated separately (qfree_only only).
  bool useQfreeNoProjection() const {
    const std::string& t = m_physics.integrationType();
    return t == "qfree_simplexify" || t == "qfree_only";
  }

  static VecExpr makeVecConst(real_t x, real_t y) {
    return VecExpr(
        [x, y](const Eigen::Vector<real_t, dim>&) {
          return Eigen::Vector<real_t, dim>{x, y};
        },
        0);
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

  // NL-2: mass equation  dt h + div(hu) = 0
  // Single-pass nonlinear RHS: NL-2 (mass), NL-3 (Bernoulli), NL-4
  // (PV/rotation).
  //
  // All three contributions share one integrator and one cell loop.
  //
  // NL-2  h-eq:  int_K F.grad(phi) - 0.5*(F.n)*phi + 0.5*(F.n)*neigh(phi)
  //         F = (h*u, h*v), central flux.
  // NL-3  mom:   int_K B*d_i(phi) - 0.5*B*n_i*phi + 0.5*B*n_i*neigh(phi)
  //         B = g*h + 0.5*(u^2+v^2), central flux.  Own-side B.
  // NL-4  mom:   int_K (zeta+f)*v*phi  (u-eq),  -(zeta+f)*u*phi  (v-eq).
  //         Volume source only; zeta = d_x v - d_y u via local grad_proj.
  //         Linear limit (zeta->0): recovers the Coriolis operator.
  //
  // All scalar weak forms use TestFunction at block 0; results scattered to
  // global blocks 0/1/2 via addComponent (block constraint -- see plan).
  void evalRHSNonlinear(
      const NLProjections& proj, vulpes::la::Vector& rhs) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    // Shared constants and geometry.
    const fe::FeExpressionConstant<dim> half(0.5);
    const fe::FeExpressionConstant<dim> g_const(m_physics.gravity());
    const fe::FeExpressionConstant<dim> f_coeff(m_physics.coriolisParameter());
    const fe::FeExpressionCellConstant<dim> half_c(stabCoeff(proj));
    fe::TestFunction<FeSpaceType, 0, 1> phi(m_context.fe_space);
    auto nrm = fe::normal(m_context.fe_space);
    auto nx = fe::spatial_component<0>(nrm);
    auto ny = fe::spatial_component<1>(nrm);

    // NL-2: mass flux F = (h*u, h*v).
    auto F = fe::make_vec(proj.h_proj * proj.u_proj, proj.h_proj * proj.v_proj);
    auto wf_vol_h = fe::inner(F, fe::grad(phi));
    auto wf_face_dh = -(half * fe::inner(F, nrm) + half_c * proj.h_proj) * phi;
    auto wf_face_nh =
        (half * fe::inner(F, nrm) + half_c * proj.h_proj) * fe::neigh(phi);

    // NL-3: Bernoulli B = g*h + 0.5*(u^2+v^2).
    auto B = g_const * proj.h_proj +
             half * (proj.u_proj * proj.u_proj + proj.v_proj * proj.v_proj);
    auto wf_vol_Bu = B * fe::spatial_component<0>(fe::grad(phi));
    auto wf_vol_Bv = B * fe::spatial_component<1>(fe::grad(phi));
    auto wf_face_dBu = -(half * B * nx + half_c * proj.u_proj) * phi;
    auto wf_face_dBv = -(half * B * ny + half_c * proj.v_proj) * phi;
    auto wf_face_nBu = (half * B * nx + half_c * proj.u_proj) * fe::neigh(phi);
    auto wf_face_nBv = (half * B * ny + half_c * proj.v_proj) * fe::neigh(phi);

    // NL-4: PV/rotation. zeta = d_x v - d_y u (local grad_proj).
    auto grad_u =
        fe::grad_proj(proj.u_vec, m_context.fe_space, m_context.dof_handler);
    auto grad_v =
        fe::grad_proj(proj.v_vec, m_context.fe_space, m_context.dof_handler);
    auto absvort =
        (fe::spatial_component<0>(grad_v) - fe::spatial_component<1>(grad_u)) +
        f_coeff;
    auto wf_vol_Ru = (absvort * proj.v_proj) * phi;
    auto wf_vol_Rv = -(absvort * proj.u_proj) * phi;

    auto& cell_manager = const_cast<CellManagerType&>(m_context.cell_manager);
    assemble::WeakFormIntegratorSimplexify integrator(
        m_mesh, cell_manager,
        std::tuple(&wf_vol_h, &wf_vol_Bu, &wf_vol_Bv, &wf_vol_Ru, &wf_vol_Rv),
        std::tuple(
            &wf_face_dh, &wf_face_nh, &wf_face_dBu, &wf_face_dBv, &wf_face_nBu,
            &wf_face_nBv));

    vulpes::la::Vector rhs_h(m_context.dof_handler);
    vulpes::la::Vector rhs_u(m_context.dof_handler);
    vulpes::la::Vector rhs_v(m_context.dof_handler);
    rhs_h.zero();
    rhs_u.zero();
    rhs_v.zero();
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();

    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      integrator.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];

      rhs_h.insertValues(integrator.getIntegral(&wf_vol_h), ii);
      rhs_h.insertValues(integrator.getIntegral(&wf_face_dh), ii);
      rhs_u.insertValues(integrator.getIntegral(&wf_vol_Bu), ii);
      rhs_u.insertValues(integrator.getIntegral(&wf_face_dBu), ii);
      rhs_u.insertValues(integrator.getIntegral(&wf_vol_Ru), ii);
      rhs_v.insertValues(integrator.getIntegral(&wf_vol_Bv), ii);
      rhs_v.insertValues(integrator.getIntegral(&wf_face_dBv), ii);
      rhs_v.insertValues(integrator.getIntegral(&wf_vol_Rv), ii);

      const auto n_neighs =
          static_cast<index_t>(m_mesh.getDualMap()[cell_id].size());
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
        const auto iin = cell_to_dof[neigh_cell_id];
        rhs_h.insertValues(integrator.getIntegral(&wf_face_nh, ni), iin);
        rhs_u.insertValues(integrator.getIntegral(&wf_face_nBu, ni), iin);
        rhs_v.insertValues(integrator.getIntegral(&wf_face_nBv, ni), iin);
      }
    }

    rhs_h.compress();
    rhs_u.compress();
    rhs_v.compress();
    vulpes::la::addComponent(rhs_h, rhs, 0);
    vulpes::la::addComponent(rhs_u, rhs, 1);
    vulpes::la::addComponent(rhs_v, rhs, 2);
  }

  // Returns the face stabilization coefficient function for
  // FeExpressionCellConstant. All methods are handled here:
  //   central:        returns 0 (no dissipation)
  //   global_rusanov: returns param * 0.5 * sqrt(g*h0)  (constant)
  //   local_rusanov:  returns param * 0.5 * sqrt(g * h_avg)  (cell-varying)
  //   local_hll:      returns param * |s_L*s_R| / (s_R-s_L) using cell-average
  //                   HLL signal speeds s_L=min(un_L-c_L, un_R-c_R),
  //                   s_R=max(un_L+c_L, un_R+c_R); less dissipative than
  //                   Rusanov for asymmetric flows; reduces to local_rusanov
  //                   when u_n=0.
  //   godunov:        throws (not implemented)
  using StabFn = vulpes::fe::FeExpressionCellConstant<dim>::FuncType;
  StabFn stabCoeff(const NLProjections& proj) const {
    const std::string& method = m_physics.stabilizationMethod();
    const real_t param = m_physics.stabilizationParameter();

    if (method == "godunov") {
      throw std::runtime_error("Godunov stabilization not yet implemented.");
    }
    if (method == "central") {
      return [](const vulpes::fe::FeValues<dim>&,
                const vulpes::fe::CellsType<dim>&) { return 0.0; };
    }
    if (method == "global_rusanov") {
      const real_t c_half = 0.5 * param * m_physics.waveSpeed();
      return [c_half](
                 const vulpes::fe::FeValues<dim>&,
                 const vulpes::fe::CellsType<dim>&) { return c_half; };
    }
    if (method == "local_rusanov") {
      const auto& h_vec_ref = proj.h_vec;
      const auto& fe_space_ref = m_context.fe_space;
      const auto& doh_ref = m_context.dof_handler;
      const real_t g_val = m_physics.gravity();
      const real_t half_p = 0.5 * param;
      return [&h_vec_ref, &fe_space_ref, &doh_ref, g_val, half_p](
                 const vulpes::fe::FeValues<dim>& fv,
                 const vulpes::fe::CellsType<dim>&) -> double {
        const auto cell_id = fv.getCellId();
        const auto dofs = doh_ref.getCellToDof()[cell_id];
        const auto range = h_vec_ref.getOwnershipRange();
        const auto data = h_vec_ref.toEigenMap();
        const auto& basis = fe_space_ref.getBasisFast();
        const Eigen::Index nqpts = fv.weights().size();
        double h_sum = 0.0;
        double w_sum = 0.0;
        for (Eigen::Index q = 0; q < nqpts; ++q) {
          const auto ref_pt = fv.qptsRef().col(q);
          double h_q = 0.0;
          for (std::size_t k = 0; k < basis.size(); ++k) {
            h_q += data[dofs[k] - range[0]] * basis[k].evaluate(ref_pt);
          }
          h_sum += h_q * fv.weightsRef()[q];
          w_sum += fv.weightsRef()[q];
        }
        return half_p * std::sqrt(g_val * std::max(0.0, h_sum / w_sum));
      };
    }
    if (method == "local_hll") {
      const auto& h_vec_ref = proj.h_vec;
      const auto& u_vec_ref = proj.u_vec;
      const auto& v_vec_ref = proj.v_vec;
      const auto& fe_space_ref = m_context.fe_space;
      const auto& doh_ref = m_context.dof_handler;
      const real_t g_val = m_physics.gravity();
      return [&h_vec_ref, &u_vec_ref, &v_vec_ref, &fe_space_ref, &doh_ref,
              g_val, param](
                 const vulpes::fe::FeValues<dim>& fv,
                 const vulpes::fe::CellsType<dim>&) -> double {
        const auto range = h_vec_ref.getOwnershipRange();
        const auto h_data = h_vec_ref.toEigenMap();
        const auto u_data = u_vec_ref.toEigenMap();
        const auto v_data = v_vec_ref.toEigenMap();
        const auto& basis = fe_space_ref.getBasisFast();

        // Weighted average of a field over the face quadrature points of a
        // cell.
        auto faceAvg = [&](const auto& data, const auto& dofs,
                           const auto& qpts_ref,
                           const auto& wts_ref) -> double {
          const Eigen::Index nq = wts_ref.size();
          double sum = 0.0, wsum = 0.0;
          for (Eigen::Index q = 0; q < nq; ++q) {
            double val_q = 0.0;
            const auto ref_pt = qpts_ref.col(q);
            for (std::size_t k = 0; k < basis.size(); ++k) {
              val_q += data[dofs[k] - range[0]] * basis[k].evaluate(ref_pt);
            }
            sum += val_q * wts_ref[q];
            wsum += wts_ref[q];
          }
          return sum / wsum;
        };

        const auto dofs_L = doh_ref.getCellToDof()[fv.getCellId()];
        const auto& qref_L = fv.qptsRef();
        const auto& wref_L = fv.weightsRef();
        const double h_L =
            std::max(0.0, faceAvg(h_data, dofs_L, qref_L, wref_L));
        const double u_L = faceAvg(u_data, dofs_L, qref_L, wref_L);
        const double v_L = faceAvg(v_data, dofs_L, qref_L, wref_L);

        double h_R = h_L, u_R = u_L, v_R = v_L;
        if (fv.hasFaceNeigh()) {
          const auto& fv_n = fv.neighValues();
          const auto dofs_R = doh_ref.getCellToDof()[fv_n.getCellId()];
          const auto& qref_R = fv_n.qptsRef();
          const auto& wref_R = fv_n.weightsRef();
          h_R = std::max(0.0, faceAvg(h_data, dofs_R, qref_R, wref_R));
          u_R = faceAvg(u_data, dofs_R, qref_R, wref_R);
          v_R = faceAvg(v_data, dofs_R, qref_R, wref_R);
        }

        const auto& nrm = fv.getFaceNormal();
        const double c_L = std::sqrt(g_val * h_L);
        const double c_R = std::sqrt(g_val * h_R);
        const double un_L = u_L * nrm[0] + v_L * nrm[1];
        const double un_R = u_R * nrm[0] + v_R * nrm[1];

        const double s_L = std::min(un_L - c_L, un_R - c_R);
        const double s_R = std::max(un_L + c_L, un_R + c_R);
        if (s_R <= s_L) {
          return 0.0;
        }
        return param * std::abs(s_L * s_R) / (s_R - s_L);
      };
    }
    throw std::runtime_error("Unknown stabilization_method: " + method);
  }

  const MeshType& m_mesh;
  DGContext m_context;
  const ShallowWaterPhysics& m_physics;
  vulpes::la::SparseMatrix m_mass;
  vulpes::la::SparseMatrix m_linear_operator;
  vulpes::la::SparseMatrix m_T_x;
  vulpes::la::SparseMatrix m_T_y;
  vulpes::la::SparseMatrix m_mass_scalar;
  vulpes::la::LinearSolver m_scalar_solver;

  // Zero u and v rows of mat so the time integrator only evolves h.
  // DOF layout is interleaved: h=3i, u=3i+1, v=3i+2.
  vulpes::la::SparseMatrix& zeroVelocityRows(vulpes::la::SparseMatrix& mat) {
    const PetscInt n_scalar =
        static_cast<PetscInt>(m_context.dof_handler.ndofs());
    std::vector<PetscInt> uv_rows;
    uv_rows.reserve(2 * n_scalar);
    for (PetscInt i = 0; i < n_scalar; ++i) {
      uv_rows.push_back(static_cast<PetscInt>(NFields) * i + 1);
      uv_rows.push_back(static_cast<PetscInt>(NFields) * i + 2);
    }
    PetscCallAbortWorld(MatZeroRows(
        mat.getPetscMatrix(), static_cast<PetscInt>(uv_rows.size()),
        uv_rows.data(), 0.0, nullptr, nullptr));
    return mat;
  }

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
    std::cout << "\n=== " << label << ": first " << n << " rows x " << n
              << " cols ===\n";
    std::cout << std::setw(18) << "";
    for (int j = 0; j < n; ++j) {
      std::cout << std::setw(9)
                << (std::to_string(j) + "[" + fn[j % NFields] + "]");
    }
    std::cout << "\n";
    for (int i = 0; i < n; ++i) {
      const std::string lbl =
          "row" + std::to_string(i) + "[" + fn[i % NFields] + ",c" +
          std::to_string(i / static_cast<int>(NFields)) + "]:";
      std::cout << std::setw(18) << lbl;
      for (int j = 0; j < n; ++j) {
        std::cout << std::fixed << std::setprecision(3) << std::setw(9)
                  << dense(i, j);
      }
      std::cout << "\n";
    }
    std::cout << "\n";
  }
};

}  // namespace shallow_water_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_DG_ASSEMBLY_HPP_
