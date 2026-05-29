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
 * @brief Discontinuous Galerkin (DG) assembly for the linear shallow water
 * equations.
 *
 * This class assembles the mass and advection matrices for the vector-valued
 * shallow water system in conservation form using modal DG methods. It supports
 * diagnostics and error computation for solution snapshots. The system
 * variables are (h, u, v), representing water height and velocities.
 *
 * Key features:
 * - Assembles block mass and advection matrices for the system.
 * - Provides diagnostics (L2 norm, mass) and error metrics for solutions.
 * - Designed for extensibility to shallow water and similar vector PDEs.
 *
 * Usage:
 *  - Construct with a mesh, physics object, and polynomial order.
 *  - Call assembleSystem() to build matrices.
 *  - Use computeDiagnostics() and computeErrors() for solution analysis.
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
        m_advection(
            m_context.dof_handler, vulpes::la::SparseMatrix::Block, NFields) {}

  void assembleSystem() {    
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    // Vector basis functions for the 3 fields U=(h, u, v) 
    //         in the shallow water equations.
    fe::TrialFunction<FeSpaceType, 0, NFields> U(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> V(m_context.fe_space);

    // name the indexes to ensure easier readability
    constexpr std::size_t h_trial_j = 0;
    constexpr std::size_t u_trial_j = 1;
    constexpr std::size_t v_trial_j = 2;
    constexpr std::size_t h_test_i = 0;
    constexpr std::size_t u_test_i = 1;
    constexpr std::size_t v_test_i = 2;

    auto wf_mass = fe::inner(U, V);

    // Build M once. This matrix is reused by time integration and by all
    // L2 projection calls via component extraction from the blocked operator.
    assemble::WeakFormIntegratorSimplexify int_smplx_mass(
        m_mesh, m_context.cell_manager, std::tuple(&wf_mass));
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_mass.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];
      const auto local_mass = int_smplx_mass.getIntegral(&wf_mass);
      m_mass.insertValuesBlocked(local_mass, ii, ii);
    }
    m_mass.compress();

    // Extract scalar diagonal mass components once and reuse in diagnostics.
    for (std::size_t f = 0; f < NFields; ++f) {
      m_mass_scalar_by_field[f] = std::make_unique<vulpes::la::SparseMatrix>(
          m_context.dof_handler, vulpes::la::SparseMatrix::Plain, 1);
      vulpes::la::extractDiagonalBlockComponent(
          m_mass, f, *m_mass_scalar_by_field[f]);
    }

    // Assemble A so the semi-discrete system is M dU/dt = A U + F(t).

    const real_t h0 = m_physics.depthConst();
    const real_t g = m_physics.gravity();


    using VecExpr = vulpes::fe::FeExpressionFunctionWrapper<dim, dim>;
    const VecExpr cx_h0(
        [h0](const Eigen::Vector<real_t, dim>& /*pt*/) {
          Eigen::Vector<real_t, dim> c;
          c[0] = h0;
          c[1] = 0.0;
          return c;
        },
        0);
    const VecExpr cy_h0(
        [h0](const Eigen::Vector<real_t, dim>& /*pt*/) {
          Eigen::Vector<real_t, dim> c;
          c[0] = 0.0;
          c[1] = h0;
          return c;
        },
        0);
    const VecExpr cx_g(
        [g](const Eigen::Vector<real_t, dim>& /*pt*/) {
          Eigen::Vector<real_t, dim> c;
          c[0] = g;
          c[1] = 0.0;
          return c;
        },
        0);
    const VecExpr cy_g(
        [g](const Eigen::Vector<real_t, dim>& /*pt*/) {
          Eigen::Vector<real_t, dim> c;
          c[0] = 0.0;
          c[1] = g;
          return c;
        },
        0);

    // This weak form does the following in components [h,u,v]:
    //  - For the (h, u) block (row=0, column=1): int [h0,0] * grad(h_test) . u_trial dx    
    auto wf_swe_cell_01 = fe::grad_contr_block<h_test_i, u_trial_j>(cx_h0, fe::grad(V), U);
    //  - For the (u, h) block (row=1, column=0): int [g,0] * grad(u_test) . h_trial dx    
    auto wf_swe_cell_10 = fe::grad_contr_block<u_test_i, h_trial_j>(cx_g, fe::grad(V), U);
    // - For the (h, v) block (row=0, column=2): int [0,h0] * grad(h_test) . v_trial dx
    auto wf_swe_cell_02 = fe::grad_contr_block<h_test_i, v_trial_j>(cy_h0, fe::grad(V), U);
    // - For the (v, h) block (row=2, column=0): int [0,g] * grad(v_test) . h_trial dx
    auto wf_swe_cell_20 = fe::grad_contr_block<v_test_i, h_trial_j>(cy_g, fe::grad(V), U);

    // ------------------------------------------------------------------
    // Face flux: central part of the linear SWE Godunov flux.
    //
    //   F_num = (1/2) A(n) (U^- + U^+)      <- this step
    //         + (1/2) |A(n)| (U^- - U^+)    <- Step 5 (dissipation)
    //
    // A(n) = nx*A_x + ny*A_y has 4 nonzero entries in the (h, u, v) basis:
    //     (0,1) = h0*nx   (0,2) = h0*ny   (1,0) = g*nx   (2,0) = g*ny
    //
    // Each entry yields one diag + one neigh face weak form, built via
    // fe::inner_block<k,l> with a scalar coefficient assembled from
    // fe::normal, scalar constants, and operator*. No new framework code.
    // ------------------------------------------------------------------
    auto nrm = fe::normal(m_context.fe_space);

    const fe::FeExpressionFunctionWrapper<dim, dim> e_x_const(
        [](const Eigen::Vector<real_t, dim>&) {
          return Eigen::Vector<real_t, dim>{1.0, 0.0};
        },
        0);
    const fe::FeExpressionFunctionWrapper<dim, dim> e_y_const(
        [](const Eigen::Vector<real_t, dim>&) {
          return Eigen::Vector<real_t, dim>{0.0, 1.0};
        },
        0);

    auto nx = fe::inner(nrm, e_x_const);
    auto ny = fe::inner(nrm, e_y_const);

    const fe::FeExpressionConstant<dim> half_h0(0.5 * h0);
    const fe::FeExpressionConstant<dim> half_g(0.5 * g);

    // Central coefficients: (1/2) of each nonzero A(n) entry.
    auto c_A_01 = half_h0 * nx;  // (h, u)
    auto c_A_02 = half_h0 * ny;  // (h, v)
    auto c_A_10 = half_g * nx;   // (u, h)
    auto c_A_20 = half_g * ny;   // (v, h)

    // diag:  -coeff * inner_block<k, l>(U, V)        (own row, own col)
    // neigh: +coeff * inner_block<k, l>(U, neigh(V)) (neigh row, own col)
    auto wf_fc_diag_01 =
        -fe::inner_block<h_test_i, u_trial_j>(c_A_01, U, V);
    auto wf_fc_diag_02 =
        -fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, V);
    auto wf_fc_diag_10 =
        -fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, V);
    auto wf_fc_diag_20 =
        -fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, V);
    auto wf_fc_neigh_01 =
        fe::inner_block<h_test_i, u_trial_j>(c_A_01, U, fe::neigh(V));
    auto wf_fc_neigh_02 =
        fe::inner_block<h_test_i, v_trial_j>(c_A_02, U, fe::neigh(V));
    auto wf_fc_neigh_10 =
        fe::inner_block<u_test_i, h_trial_j>(c_A_10, U, fe::neigh(V));
    auto wf_fc_neigh_20 =
        fe::inner_block<v_test_i, h_trial_j>(c_A_20, U, fe::neigh(V));

    // ------------------------------------------------------------------
    // Dissipation: (1/2) |A(n)| (U^- - U^+).
    // |A(n)| is block-diagonal between h and (u, v) and even in n (so
    // |A(-n)| = |A(n)|), hence the diag/neigh sign convention is the
    // same as for the central part.
    //
    // Nonzero entries (5 total, with (1,2) = (2,1) by symmetry):
    //   (0,0) = c        (1,1) = c*nx^2
    //   (1,2) = c*nx*ny  (2,1) = c*nx*ny    (shared coefficient)
    //   (2,2) = c*ny^2
    // ------------------------------------------------------------------
    const real_t c_wave = std::sqrt(g * h0);
    const fe::FeExpressionConstant<dim> half_c(0.5 * c_wave);

    auto c_D_11 = half_c * nx * nx;  // (u, u)
    auto c_D_12 = half_c * nx * ny;  // (u, v) and (v, u) -- shared
    auto c_D_22 = half_c * ny * ny;  // (v, v)
    // (h, h) uses half_c directly (no n components).

    auto wf_fd_diag_00 =
        -fe::inner_block<h_test_i, h_trial_j>(half_c, U, V);
    auto wf_fd_diag_11 =
        -fe::inner_block<u_test_i, u_trial_j>(c_D_11, U, V);
    auto wf_fd_diag_12 =
        -fe::inner_block<u_test_i, v_trial_j>(c_D_12, U, V);
    auto wf_fd_diag_21 =
        -fe::inner_block<v_test_i, u_trial_j>(c_D_12, U, V);
    auto wf_fd_diag_22 =
        -fe::inner_block<v_test_i, v_trial_j>(c_D_22, U, V);
    auto wf_fd_neigh_00 =
        fe::inner_block<h_test_i, h_trial_j>(half_c, U, fe::neigh(V));
    auto wf_fd_neigh_11 =
        fe::inner_block<u_test_i, u_trial_j>(c_D_11, U, fe::neigh(V));
    auto wf_fd_neigh_12 =
        fe::inner_block<u_test_i, v_trial_j>(c_D_12, U, fe::neigh(V));
    auto wf_fd_neigh_21 =
        fe::inner_block<v_test_i, u_trial_j>(c_D_12, U, fe::neigh(V));
    auto wf_fd_neigh_22 =
        fe::inner_block<v_test_i, v_trial_j>(c_D_22, U, fe::neigh(V));

    assemble::WeakFormIntegratorSimplexify int_smplx_swe(
        m_mesh, m_context.cell_manager,
        std::tuple(
            &wf_swe_cell_01, &wf_swe_cell_10, &wf_swe_cell_02, &wf_swe_cell_20),
        std::tuple(
            &wf_fc_diag_01, &wf_fc_diag_02, &wf_fc_diag_10, &wf_fc_diag_20,
            &wf_fc_neigh_01, &wf_fc_neigh_02, &wf_fc_neigh_10,
            &wf_fc_neigh_20, &wf_fd_diag_00, &wf_fd_diag_11, &wf_fd_diag_12,
            &wf_fd_diag_21, &wf_fd_diag_22, &wf_fd_neigh_00, &wf_fd_neigh_11,
            &wf_fd_neigh_12, &wf_fd_neigh_21, &wf_fd_neigh_22));

    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_swe.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];

      Eigen::Matrix<real_t, Eigen::Dynamic, Eigen::Dynamic> local_cell =
          int_smplx_swe.getIntegral(&wf_swe_cell_01);
      local_cell += int_smplx_swe.getIntegral(&wf_swe_cell_10);
      local_cell += int_smplx_swe.getIntegral(&wf_swe_cell_02);
      local_cell += int_smplx_swe.getIntegral(&wf_swe_cell_20);
      const Eigen::Map<const Eigen::MatrixXd> local_cell_map(
          local_cell.data(), local_cell.rows(), local_cell.cols());
      m_advection.insertValuesBlocked(local_cell_map, ii, ii);

      // Sum the 9 diag contributions (4 central + 5 dissipation) at (ii, ii).
      Eigen::Matrix<real_t, Eigen::Dynamic, Eigen::Dynamic> local_face_diag =
          int_smplx_swe.getIntegral(&wf_fc_diag_01);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fc_diag_02);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fc_diag_10);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fc_diag_20);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fd_diag_00);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fd_diag_11);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fd_diag_12);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fd_diag_21);
      local_face_diag += int_smplx_swe.getIntegral(&wf_fd_diag_22);
      const Eigen::Map<const Eigen::MatrixXd> local_face_diag_map(
          local_face_diag.data(), local_face_diag.rows(),
          local_face_diag.cols());
      m_advection.insertValuesBlocked(local_face_diag_map, ii, ii);

      const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
        const auto iin = cell_to_dof[neigh_cell_id];
        // Sum the 9 neigh contributions (4 central + 5 dissipation).
        Eigen::Matrix<real_t, Eigen::Dynamic, Eigen::Dynamic> local_face_neigh =
            int_smplx_swe.getIntegral(&wf_fc_neigh_01, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fc_neigh_02, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fc_neigh_10, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fc_neigh_20, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fd_neigh_00, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fd_neigh_11, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fd_neigh_12, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fd_neigh_21, ni);
        local_face_neigh += int_smplx_swe.getIntegral(&wf_fd_neigh_22, ni);
        const Eigen::Map<const Eigen::MatrixXd> local_face_neigh_map(
            local_face_neigh.data(), local_face_neigh.rows(),
            local_face_neigh.cols());
        m_advection.insertValuesBlocked(local_face_neigh_map, iin, ii);
      }
    }

    m_advection.compress();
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

      vulpes::la::Vector M_comp(m_context.dof_handler);
      m_mass_scalar_by_field[f]->vmult(comps[f], M_comp);
      const real_t l2_sq_f = vulpes::la::dot(comps[f], M_comp);
      diag.l2_norm_by_field[f] = std::sqrt(std::max<real_t>(0.0, l2_sq_f));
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
    real_t errDG;
  };

  template <typename ExactComponentFn>
  ErrorMetrics computeErrors(
      const vulpes::la::Vector& u_computed,
      const vulpes::la::Vector& u_exact_projected,
      ExactComponentFn exact_component_fn = nullptr) const {
    namespace assemble = vulpes::assemble;

    ErrorMetrics errors;

    errors.errL2 = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_projected, m_mass);

    auto& cell_manager_nonconst =
        const_cast<CellManagerType&>(m_context.cell_manager);
    const auto comps = vulpes::la::extractAllComponents<NFields>(
        u_computed, m_context.dof_handler);

    double sum_sq = 0.0;
    for (std::size_t f = 0; f < NFields; ++f) {
      // Wrap per-component exact value into a scalar FE expression.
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

    errors.errDG = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_projected, m_advection);

    return errors;
  }

  DGContext& getContext() { return m_context; }
  const DGContext& getContext() const { return m_context; }
  const MeshType& getMesh() const { return m_mesh; }
  vulpes::la::SparseMatrix& massMatrix() { return m_mass; }
  vulpes::la::SparseMatrix& advectionMatrix() { return m_advection; }
  const vulpes::la::SparseMatrix& massMatrix() const { return m_mass; }
  const vulpes::la::SparseMatrix& advectionMatrix() const {
    return m_advection;
  }

 private:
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

  const MeshType& m_mesh;
  DGContext m_context;
  const ShallowWaterPhysics& m_physics;
  vulpes::la::SparseMatrix m_mass;
  vulpes::la::SparseMatrix m_advection;
  std::array<std::unique_ptr<vulpes::la::SparseMatrix>, NFields>
      m_mass_scalar_by_field;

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
        mat.getPetscMatrix(),
        static_cast<PetscInt>(uv_rows.size()),
        uv_rows.data(),
        0.0, nullptr, nullptr));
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
    for (int j = 0; j < n; ++j)
      std::cout << std::setw(9)
                << (std::to_string(j) + "[" + fn[j % NFields] + "]");
    std::cout << "\n";
    for (int i = 0; i < n; ++i) {
      const std::string lbl =
          "row" + std::to_string(i) + "[" + fn[i % NFields] + ",c" +
          std::to_string(i / static_cast<int>(NFields)) + "]:";
      std::cout << std::setw(18) << lbl;
      for (int j = 0; j < n; ++j)
        std::cout << std::fixed << std::setprecision(3) << std::setw(9)
                  << dense(i, j);
      std::cout << "\n";
    }
    std::cout << "\n";
  }
};

}  // namespace shallow_water_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_DG_ASSEMBLY_HPP_
