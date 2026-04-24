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

#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_DG_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_DG_ASSEMBLY_HPP_

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <tuple>
#include <type_traits>

#include "examples/assembly/advection/advection_physics.hpp"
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

namespace advection_example {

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

class DGAssembly {
 public:
  DGAssembly(
      const MeshType& mesh,
      const AdvectionPhysics& physics,
      std::size_t polynomial_order)
      : m_mesh(mesh),
        m_context(mesh, polynomial_order),
        m_physics(physics),
        m_mass(m_context.dof_handler),
        m_advection(m_context.dof_handler) {}

  void assembleSystem() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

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
      m_mass.insertValues(int_smplx_mass.getIntegral(&wf_mass), ii, ii);
    }
    m_mass.compress();

    auto velocity = m_physics.velocityExpression();

    // DG weak form using integration by parts gives:
    // c.grad(u).v = -u c.grad(v) +
    //       (face) (0.5(vel.n + |vel.n|)) u v - (face) (0.5(vel.n + |vel.n|))
    //       u neigh(v)
    // Brezzi, Marini, Suli (2004) "Discontinuous Galerkin methods for
    // first-order hyperbolic problems" Upwind flux: 0.5 * (|vel.n| + vel.n)
    //
    // For variable velocity the flux must evaluate c(x_face).n at each face
    // centroid; for constant velocity the scalar dot product suffices.
    // Advection matrix assembly: for variable velocity the upwind flux must
    // evaluate c(x_face).n at the face centroid; for constant velocity it uses
    // the nominal scalar components.
    const auto upwind =
        m_physics.isVariableVelocity()
            ? assemble::dg::createUpwindFlux<dim>(
                  [this](const Eigen::Vector<double, dim>& pt) {
                    return m_physics.velocityAtPoint(pt);
                  })
            : assemble::dg::createUpwindFlux<dim>(
                  m_physics.velocityX(), m_physics.velocityY());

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
      m_advection.insertValues(
          int_smplx_advec.getIntegral(&wf_advec_cell), ii, ii);
      // cell_contrib.insertValues(
      //     int_smplx_advec.getIntegral(&wf_advec_cell), ii, ii);

      // Diagonal face contribution: upwind * u * v (accumulated over all faces)
      m_advection.insertValues(
          int_smplx_advec.getIntegral(&wf_advec_face_diag), ii, ii);
      // face_diag_contrib.insertValues(
      //     int_smplx_advec.getIntegral(&wf_advec_face_diag), ii, ii);

      // Assemble neighbor coupling contributions (per face)
      const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
        const auto iin = cell_to_dof[neigh_cell_id];

        // Matrix position: (row=test, col=trial) = (neighbor_dof, current_dof)
        // = (iin, ii)
        m_advection.insertValues(
            int_smplx_advec.getIntegral(&wf_advec_face_neigh, ni), iin, ii);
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
    solver.setOperators(m_mass);
    solver.solve(rhs, projected);
    return projected;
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
    vulpes::la::Vector M_u(m_context.dof_handler);
    m_mass.vmult(u, M_u);
    diag.l2_norm = std::sqrt(vulpes::la::dot(u, M_u));

    // Mass: integral of u
    using FeSpaceRef = std::remove_cvref_t<decltype(m_context.fe_space)>;
    using DofHandlerRef = std::remove_cvref_t<decltype(m_context.dof_handler)>;
    fe::FeExpressionFeProjection<dim, FeSpaceRef, DofHandlerRef> u_expr(
        u, m_context.fe_space, m_context.dof_handler);

    // Need non-const cell manager for integration
    auto& cell_manager_nonconst =
        const_cast<CellManagerType&>(m_context.cell_manager);
    diag.mass = assemble::dg::integrateFeExpression(
        m_mesh, cell_manager_nonconst, u_expr);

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

  template <typename Expression>
  ErrorMetrics computeErrors(
      const vulpes::la::Vector& u_computed,
      const vulpes::la::Vector& u_exact_projected,
      const Expression& u_exact_expr) const {
    namespace assemble = vulpes::assemble;

    ErrorMetrics errors;

    errors.errL2 = assemble::dg::computeError(
        m_context.dof_handler, u_computed, u_exact_projected, m_mass);

    // Need non-const cell manager for integration (API limitation)
    auto& cell_manager_nonconst =
        const_cast<CellManagerType&>(m_context.cell_manager);
    errors.errL2_integral = assemble::dg::computeL2Error(
        m_mesh, cell_manager_nonconst, m_context.dof_handler, u_computed,
        u_exact_expr);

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
  const MeshType& m_mesh;
  DGContext m_context;
  const AdvectionPhysics& m_physics;
  vulpes::la::SparseMatrix m_mass;
  vulpes::la::SparseMatrix m_advection;
};

}  // namespace advection_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_ADVECTION_DG_ASSEMBLY_HPP_
