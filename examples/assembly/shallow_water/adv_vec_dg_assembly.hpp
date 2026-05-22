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
#include <tuple>
#include <type_traits>

#include "examples/assembly/shallow_water/adv_vec_physics.hpp"
#include "examples/assembly/shallow_water/dof_compose_decompose.hpp"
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

namespace shallow_water_example {

using index_t = int32_t;
using MeshType = vulpes::geometry::Mesh2D<real_t, index_t>;
using FeSpaceType = vulpes::fe::FeSpaceModalLegendreDQ<dim>;
using CellManagerType = vulpes::assemble::CellManager<MeshType, FeSpaceType>;
using DofHandlerType = vulpes::dofs::DofHandler<MeshType>;

template <std::size_t NFields>
constexpr bool kUseBlockAssembly = (NFields > 1);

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

template <
    std::size_t NFields = 1,
    typename PhysicsType = ::AdvectionPhysics<NFields>>
class DGAssembly {
  static_assert(NFields >= 1, "NFields must be >= 1");
  static_assert(
      requires(const PhysicsType& physics) {
        physics.velocityAtPoint(Eigen::Vector<double, 2>{});
        physics.velocityExpression();
      },
      "PhysicsType must provide velocityAtPoint(pt) and velocityExpression()");

 public:
  DGAssembly(
      const MeshType& mesh,
      const PhysicsType& physics,
      std::size_t polynomial_order)
      : m_mesh(mesh),
        m_context(mesh, polynomial_order),
        m_physics(physics),
        m_mass(
            m_context.dof_handler,
            kUseBlockAssembly<NFields> ? vulpes::la::SparseMatrix::Block
                                       : vulpes::la::SparseMatrix::Plain,
            NFields),
        m_mass_scalar(
            m_context.dof_handler, vulpes::la::SparseMatrix::Plain, 1),
        m_advection(
            m_context.dof_handler,
            kUseBlockAssembly<NFields> ? vulpes::la::SparseMatrix::Block
                                       : vulpes::la::SparseMatrix::Plain,
            NFields) {}

  void assembleSystem() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    // Generic multi-field support: assemble scalar local operators and lift
    // them to block-diagonal form for NFields > 1.
    fe::TrialFunction u(m_context.fe_space);
    fe::TestFunction v(m_context.fe_space);

    auto wf_mass = u * v;

    // Mass matrix assembly (does not depend on velocity).
    // (could be qfree, when i-j in qfre is fixed)
    assemble::WeakFormIntegratorSimplexify int_smplx_mass(
        m_mesh, m_context.cell_manager, std::tuple(&wf_mass));
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_mass.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];
      if constexpr (kUseBlockAssembly<NFields>) {
        const Eigen::MatrixXd blk =
            expandScalarToBlockDiagonal(int_smplx_mass.getIntegral(&wf_mass));
        const Eigen::Map<const Eigen::MatrixXd> blk_map(
            blk.data(), blk.rows(), blk.cols());
        m_mass.insertValuesBlocked(blk_map, ii, ii);
        m_mass_scalar.insertValues(
            int_smplx_mass.getIntegral(&wf_mass), ii, ii);
      } else {
        m_mass.insertValues(int_smplx_mass.getIntegral(&wf_mass), ii, ii);
      }
    }
    m_mass.compress();
    if constexpr (kUseBlockAssembly<NFields>) {
      m_mass_scalar.compress();
    }

    auto velocity = m_physics.velocityExpression();

    // DG weak form using integration by parts gives:
    // c.grad(u).v = -u c.grad(v) +
    //       (face) (0.5(vel.n + |vel.n|)) u v - (face) (0.5(vel.n + |vel.n|))
    //       u neigh(v)
    // Brezzi, Marini, Suli (2004) "Discontinuous Galerkin methods for
    // first-order hyperbolic problems" Upwind flux: 0.5 * (|vel.n| + vel.n)
    //
    // Use a unified upwind path; velocityAtPoint() in AdvectionPhysics handles
    // both constant and variable velocity modes.
    const auto upwind = assemble::dg::createUpwindFlux<dim>(
        [this](const Eigen::Vector<double, dim>& pt) {
          return m_physics.velocityAtPoint(pt);
        });

    // RK4 integrator uses: M du/dt = A*u + F(t)
    // For u_t + c.grad(u) = 0 with F=0, we have: du/dt = M^{-1}*A*u =
    // -c.grad(u) Standard DG weak form gives raw terms for c.grad(u); negate
    // all terms to build A as the discrete -c.grad operator used on the RK4
    // rhs.
    auto wf_advec_cell = u * fe::inner(velocity, fe::grad(v));
    auto wf_advec_face_diag = -upwind * u * v;
    auto wf_advec_face_neigh = upwind * u * fe::neigh(v);

    assemble::WeakFormIntegratorSimplexify int_smplx_advec(
        m_mesh, m_context.cell_manager, std::tuple(&wf_advec_cell),
        std::tuple(&wf_advec_face_diag, &wf_advec_face_neigh));

    // Temporary matrices for debugging
    // vulpes::la::SparseMatrix cell_contrib(m_context.dof_handler);
    // vulpes::la::SparseMatrix face_diag_contrib(m_context.dof_handler);

    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_advec.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];

      // Cell volume integral
      if constexpr (kUseBlockAssembly<NFields>) {
        const Eigen::MatrixXd blk = expandScalarToBlockDiagonal(
            int_smplx_advec.getIntegral(&wf_advec_cell));
        const Eigen::Map<const Eigen::MatrixXd> blk_map(
            blk.data(), blk.rows(), blk.cols());
        m_advection.insertValuesBlocked(blk_map, ii, ii);
      } else {
        m_advection.insertValues(
            int_smplx_advec.getIntegral(&wf_advec_cell), ii, ii);
      }
      // cell_contrib.insertValues(
      //     int_smplx_advec.getIntegral(&wf_advec_cell), ii, ii);

      // Diagonal face contribution: upwind * u * v (accumulated over all faces)
      if constexpr (kUseBlockAssembly<NFields>) {
        const Eigen::MatrixXd blk = expandScalarToBlockDiagonal(
            int_smplx_advec.getIntegral(&wf_advec_face_diag));
        const Eigen::Map<const Eigen::MatrixXd> blk_map(
            blk.data(), blk.rows(), blk.cols());
        m_advection.insertValuesBlocked(blk_map, ii, ii);
      } else {
        m_advection.insertValues(
            int_smplx_advec.getIntegral(&wf_advec_face_diag), ii, ii);
      }
      // face_diag_contrib.insertValues(
      //     int_smplx_advec.getIntegral(&wf_advec_face_diag), ii, ii);

      // Assemble neighbor coupling contributions (per face)
      const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
        const auto iin = cell_to_dof[neigh_cell_id];

        // Matrix position: (row=test, col=trial) = (neighbor_dof, current_dof)
        // = (iin, ii)
        if constexpr (kUseBlockAssembly<NFields>) {
          const Eigen::MatrixXd blk = expandScalarToBlockDiagonal(
              int_smplx_advec.getIntegral(&wf_advec_face_neigh, ni));
          const Eigen::Map<const Eigen::MatrixXd> blk_map(
              blk.data(), blk.rows(), blk.cols());
          m_advection.insertValuesBlocked(blk_map, iin, ii);
        } else {
          m_advection.insertValues(
              int_smplx_advec.getIntegral(&wf_advec_face_neigh, ni), iin, ii);
        }
      }
    }
    // cell_contrib.compress();
    // face_diag_contrib.compress();
    m_advection.compress();

    // Optionally print the separate contributions for debugging
    // std::cout << "Cell contribution matrix:" << std::endl;
    // cell_contrib.print();
    // std::cout << "Face diagonal contribution matrix:" << std::endl;
    // face_diag_contrib.print();
    // std::cout << "Total advection matrix (cell + face_diag):" << std::endl;
    // m_advection.print();
  }

  template <typename Expression>
  vulpes::la::Vector projectExpression(const Expression& expr) {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    fe::TestFunction v(m_context.fe_space);
    auto wf_projection = expr * v;

    assemble::WeakFormIntegratorSimplexify int_smplx_projection(
        m_mesh, m_context.cell_manager, std::tuple(&wf_projection),
        std::tuple());

    // Always project into a scalar (block_size=1) vector.  Callers that need
    // a blocked (NFields>1) result must compose via composeBlockedVector.
    vulpes::la::Vector rhs(m_context.dof_handler);
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_projection.integrate(cell_id);
      rhs.insertValues(
          int_smplx_projection.getIntegral(&wf_projection),
          m_context.dof_handler.getCellToDof()[cell_id]);
    }
    rhs.compress();

    vulpes::la::Vector projected(m_context.dof_handler);
    vulpes::la::LinearSolver solver(
        vulpes::la::LinearSolver::PrecondOnly, vulpes::la::LinearSolver::LU);
    if constexpr (kUseBlockAssembly<NFields>) {
      solver.setOperators(m_mass_scalar);
    } else {
      solver.setOperators(m_mass);
    }
    solver.solve(rhs, projected);
    return projected;
  }

  template <std::size_t VecSize, typename Expression>
  vulpes::la::Vector projectExpressionBlockedSubset(
      const Expression& expr, std::size_t component_offset) {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    static_assert(
        NFields > 1, "projectExpressionBlockedSubset is for NFields > 1");
    static_assert(
        VecSize == dim,
        "projectExpressionBlockedSubset requires VecSize == dim");

    assert(component_offset + VecSize <= NFields);

    fe::TestFunction<FeSpaceType, 0, VecSize> v(m_context.fe_space);
    auto wf_projection = fe::inner(expr, v);

    assemble::WeakFormIntegratorSimplexify int_smplx_projection(
        m_mesh, m_context.cell_manager, std::tuple(&wf_projection),
        std::tuple());

    vulpes::la::Vector rhs(m_context.dof_handler, NFields);
    const auto& cell_to_dof = m_context.dof_handler.getCellToDof();
    const Eigen::Index ndof_comp = m_context.fe_space.getBasis().size();

    std::array<PetscScalar, NFields> block_values{};
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_projection.integrate(cell_id);
      const auto local = int_smplx_projection.getIntegral(&wf_projection);

      for (Eigen::Index i = 0; i < ndof_comp; ++i) {
        block_values.fill(0.0);
        for (std::size_t c = 0; c < VecSize; ++c) {
          block_values[component_offset + c] = local(
              i * static_cast<Eigen::Index>(VecSize) +
                  static_cast<Eigen::Index>(c),
              0);
        }
        const PetscInt block_index = cell_to_dof[cell_id][i];
        rhs.insertValuesBlocked(
            block_values.data(), &block_index, 1, ADD_VALUES);
      }
    }
    rhs.compress();

    vulpes::la::Vector projected(m_context.dof_handler, NFields);
    vulpes::la::LinearSolver solver(
        vulpes::la::LinearSolver::PrecondOnly, vulpes::la::LinearSolver::LU);
    solver.setOperators(m_mass);
    solver.solve(rhs, projected);
    return projected;
  }

  template <typename Expression>
  vulpes::la::Vector projectExpressionBlocked(const Expression& expr) {
    static_assert(
        NFields == dim, "projectExpressionBlocked requires NFields == dim");
    return projectExpressionBlockedSubset<dim>(expr, 0);
  }

  // Diagnostics for a single solution snapshot
  struct Diagnostic {
    real_t time;
    real_t l2_norm;
    real_t mass;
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
    vulpes::la::Vector M_u(
        m_context.dof_handler, kUseBlockAssembly<NFields> ? NFields : 1);
    m_mass.vmult(u, M_u);
    diag.l2_norm = std::sqrt(vulpes::la::dot(u, M_u));

    // Mass: integral of u
    if constexpr (NFields == 1) {
      using FeSpaceRef = std::remove_cvref_t<decltype(m_context.fe_space)>;
      using DofHandlerRef =
          std::remove_cvref_t<decltype(m_context.dof_handler)>;
      fe::FeExpressionFeProjection<dim, FeSpaceRef, DofHandlerRef> u_expr(
          u, m_context.fe_space, m_context.dof_handler);

      // Need non-const cell manager for integration
      auto& cell_manager_nonconst =
          const_cast<CellManagerType&>(m_context.cell_manager);
      diag.mass = assemble::dg::integrateFeExpression(
          m_mesh, cell_manager_nonconst, u_expr);
    } else {
      // Decompose into scalar components and integrate each independently.
      auto& cell_manager_nonconst =
          const_cast<CellManagerType&>(m_context.cell_manager);
      const auto comps =
          utilities::decomposeAllComponents<NFields>(u, m_context.dof_handler);

      using FeSpaceRef = std::remove_cvref_t<decltype(m_context.fe_space)>;
      using DofHandlerRef =
          std::remove_cvref_t<decltype(m_context.dof_handler)>;

      diag.mass = 0.0;
      for (std::size_t f = 0; f < NFields; ++f) {
        fe::FeExpressionFeProjection<dim, FeSpaceRef, DofHandlerRef> comp_expr(
            comps[f], m_context.fe_space, m_context.dof_handler);
        diag.mass += assemble::dg::integrateFeExpression(
            m_mesh, cell_manager_nonconst, comp_expr);
      }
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

  template <typename Expression, typename ExactComponentFn = std::nullptr_t>
  ErrorMetrics computeErrors(
      const vulpes::la::Vector& u_computed,
      const vulpes::la::Vector& u_exact_projected,
      const Expression& u_exact_expr,
      ExactComponentFn exact_component_fn = nullptr) const {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    ErrorMetrics errors;

    errors.errL2 = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_projected, m_mass);

    if constexpr (NFields == 1) {
      // Need non-const cell manager for integration (API limitation)
      auto& cell_manager_nonconst =
          const_cast<CellManagerType&>(m_context.cell_manager);
      errors.errL2_integral = assemble::dg::computeL2Error(
          m_mesh, cell_manager_nonconst, m_context.dof_handler, u_computed,
          u_exact_expr);
    } else {
      if constexpr (!std::is_same_v<
                        std::decay_t<ExactComponentFn>, std::nullptr_t>) {
        auto& cell_manager_nonconst =
            const_cast<CellManagerType&>(m_context.cell_manager);
        const auto comps = utilities::decomposeAllComponents<NFields>(
            u_computed, m_context.dof_handler);
        double sum_sq = 0.0;
        for (std::size_t f = 0; f < NFields; ++f) {
          // Wrap per-component exact value into a scalar FE expression.
          fe::FeExpressionFunctionWrapper<dim> comp_exact(
              [&exact_component_fn, f](const Eigen::Vector<real_t, dim>& pt)
                  -> real_t { return exact_component_fn(pt, f); },
              0);
          const double e = assemble::dg::computeL2Error(
              m_mesh, cell_manager_nonconst, m_context.dof_handler, comps[f],
              comp_exact);
          sum_sq += e * e;
        }
        errors.errL2_integral = std::sqrt(sum_sq);
      } else {
        errors.errL2_integral = std::numeric_limits<real_t>::quiet_NaN();
      }
    }

    errors.errDG = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_projected, m_advection);

    return errors;
  }

  DGContext& getContext() { return m_context; }
  const DGContext& getContext() const { return m_context; }
  vulpes::la::SparseMatrix& massMatrix() { return m_mass; }
  vulpes::la::SparseMatrix& advectionMatrix() { return m_advection; }
  const vulpes::la::SparseMatrix& massMatrix() const { return m_mass; }
  const vulpes::la::SparseMatrix& advectionMatrix() const {
    return m_advection;
  }

 private:
  static Eigen::MatrixXd expandScalarToBlockDiagonal(
      const Eigen::Map<const Eigen::MatrixXd>& scalar_local) {
    const Eigen::Index n = scalar_local.rows();
    Eigen::MatrixXd block_local =
        Eigen::MatrixXd::Zero(n * NFields, n * NFields);
    for (Eigen::Index r = 0; r < n; ++r) {
      for (Eigen::Index c = 0; c < n; ++c) {
        const double v = scalar_local(r, c);
        for (std::size_t f = 0; f < NFields; ++f) {
          block_local(
              r * NFields + static_cast<Eigen::Index>(f),
              c * NFields + static_cast<Eigen::Index>(f)) = v;
        }
      }
    }
    return block_local;
  }

  const MeshType& m_mesh;
  DGContext m_context;
  const PhysicsType& m_physics;
  vulpes::la::SparseMatrix m_mass;
  vulpes::la::SparseMatrix
      m_mass_scalar;  // scalar (block_size=1) mass for projectExpression
  vulpes::la::SparseMatrix m_advection;
};

}  // namespace shallow_water_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_ADV_VEC_DG_ASSEMBLY_HPP_
