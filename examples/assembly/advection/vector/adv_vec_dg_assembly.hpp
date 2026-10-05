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

#ifndef VULPES_EXAMPLES_ASSEMBLY_ADVECTION_VECTOR_ADV_VEC_DG_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_ADVECTION_VECTOR_ADV_VEC_DG_ASSEMBLY_HPP_

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <tuple>
#include <type_traits>

#include "examples/assembly/advection/vector/adv_vec_physics.hpp"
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

namespace advection_vector_example {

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

template <
    std::size_t NFields = 1,
    typename PhysicsType = ::AdvectionPhysics<NFields>>
class DGAssembly {
  static_assert(NFields >= 1, "NFields must be >= 1");
  static_assert(
      requires(const PhysicsType& physics) {
        physics.velocityAtPoint(Eigen::Vector<double, 2>{});
        physics.velocityExpression(std::size_t{});
      },
      "PhysicsType must provide velocityAtPoint(pt) and "
      "velocityExpression(fe_order)");

 public:
  DGAssembly(
      const MeshType& mesh,
      const PhysicsType& physics,
      std::size_t polynomial_order)
      : m_mesh(mesh),
        m_context(mesh, polynomial_order),
        m_physics(physics),
        m_mass(m_context.dof_handler, vulpes::la::SparseMatrix::Block, NFields),
        m_mass_scalar(m_context.dof_handler),
        m_advection(
            m_context.dof_handler, vulpes::la::SparseMatrix::Block, NFields) {}

  void assembleSystem() {
    namespace fe = vulpes::fe;
    namespace assemble = vulpes::assemble;

    fe::TrialFunction<FeSpaceType, 0, NFields> u(m_context.fe_space);
    fe::TestFunction<FeSpaceType, 0, NFields> v(m_context.fe_space);

    auto wf_mass = fe::inner(u, v);

    // Build M once. This matrix is reused by time integration.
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

    // Scalar mass, equal to each diagonal block of M. Used by the per-field
    // L2 projections and norms.
    fe::TrialFunction u_scalar(m_context.fe_space);
    fe::TestFunction v_scalar(m_context.fe_space);
    auto wf_mass_scalar = u_scalar * v_scalar;
    assemble::WeakFormIntegratorSimplexify int_smplx_mass_scalar(
        m_mesh, m_context.cell_manager, std::tuple(&wf_mass_scalar));
    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_mass_scalar.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];
      m_mass_scalar.insertValues(
          int_smplx_mass_scalar.getIntegral(&wf_mass_scalar), ii, ii);
    }
    m_mass_scalar.compress();

    auto velocity = m_physics.velocityExpression(m_context.fe_space.order());

    // DG weak form using integration by parts gives:
    // c.grad(u).v = -u c.grad(v) +
    //       (face) (0.5(vel.n + |vel.n|)) u v - (face)
    //       (0.5(vel.n + |vel.n|)) u neigh(v)
    const auto upwind = assemble::dg::createUpwindFlux<dim>(
        [this](const Eigen::Vector<double, dim>& pt) {
          return m_physics.velocityAtPoint(pt);
        });

    // Assemble A so the semi-discrete system is M du/dt = A u + F(t).
    // Cell term and face terms are inserted separately to keep the DG form
    // mapping explicit in the code.
    auto wf_advec_cell = fe::grad_contr(velocity, fe::grad(v), u);
    auto wf_advec_face_diag = -upwind * fe::inner(u, v);
    auto wf_advec_face_neigh = upwind * fe::inner(u, fe::neigh(v));

    assemble::WeakFormIntegratorSimplexify int_smplx_advec(
        m_mesh, m_context.cell_manager, std::tuple(&wf_advec_cell),
        std::tuple(&wf_advec_face_diag, &wf_advec_face_neigh));

    for (index_t cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx_advec.integrate(cell_id);
      const auto ii = cell_to_dof[cell_id];

      const auto local_cell = int_smplx_advec.getIntegral(&wf_advec_cell);
      m_advection.insertValuesBlocked(local_cell, ii, ii);

      const auto local_face_diag =
          int_smplx_advec.getIntegral(&wf_advec_face_diag);
      m_advection.insertValuesBlocked(local_face_diag, ii, ii);

      const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
      for (index_t ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
        const auto iin = cell_to_dof[neigh_cell_id];
        const auto local_face_neigh =
            int_smplx_advec.getIntegral(&wf_advec_face_neigh, ni);
        m_advection.insertValuesBlocked(local_face_neigh, iin, ii);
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
      m_mass_scalar.vmult(comps[f], M_comp);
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

    const std::size_t fe_order = m_context.fe_space.order();
    double sum_sq = 0.0;
    for (std::size_t f = 0; f < NFields; ++f) {
      // Wrap per-component exact value into a scalar FE expression.
      vulpes::fe::FeExpressionFunctionWrapper<dim> comp_exact(
          [&exact_component_fn, f](const Eigen::Vector<real_t, dim>& pt)
              -> real_t { return exact_component_fn(pt, f); },
          utilities::referenceFunctionOrder(fe_order));
      const double e = assemble::dg::computeL2Error(
          m_mesh, cell_manager_nonconst, m_context.dof_handler, comps[f],
          comp_exact, utilities::errorNormQuadratureDegree(fe_order));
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
  const vulpes::la::SparseMatrix& scalarMassMatrix() const {
    return m_mass_scalar;
  }
  const vulpes::la::SparseMatrix& advectionMatrix() const {
    return m_advection;
  }

 private:
  const MeshType& m_mesh;
  DGContext m_context;
  const PhysicsType& m_physics;
  vulpes::la::SparseMatrix m_mass;
  vulpes::la::SparseMatrix m_mass_scalar;
  vulpes::la::SparseMatrix m_advection;
};

}  // namespace advection_vector_example

#endif  // VULPES_EXAMPLES_ASSEMBLY_ADVECTION_VECTOR_ADV_VEC_DG_ASSEMBLY_HPP_
