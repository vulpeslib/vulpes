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

// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

// DG assembly class for the heat equation, generic in dimension and mesh type.
// VTK export and convergence output are handled by the calling main file.

#ifndef VULPES_EXAMPLES_ASSEMBLY_HEAT_HEAT_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_HEAT_HEAT_ASSEMBLY_HPP_

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <tuple>

#include "heat_physics.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/timeintegration/cranknicolson_generalized.hpp"
#include "vulpes/utils/pcout.hpp"

using namespace vulpes;

template <std::size_t Dim, typename MeshType>
struct DGContext {
  using FeSpaceType = fe::FeSpaceModalLegendreDQ<Dim>;
  using CellManagerType = assemble::CellManager<MeshType, FeSpaceType>;
  using DofHandlerType = dofs::DofHandler<MeshType>;

  FeSpaceType fe_space;
  mutable CellManagerType cell_manager;
  DofHandlerType dof_handler;

  explicit DGContext(const MeshType& mesh, std::size_t order)
      : fe_space(order), cell_manager(mesh, fe_space), dof_handler(mesh) {
    dof_handler.distributeDofs(fe_space);
  }
};

template <std::size_t Dim, typename MeshType>
class HeatDgAssembly {
 public:
  using HeatReal = double;
  using HeatIndex = int32_t;
  using Physics = HeatPhysics<Dim>;
  using Context = DGContext<Dim, MeshType>;
  using ForceFunc = timeintegration::CrankNicolsonGeneralized::ForceFunc;

  HeatDgAssembly(const MeshType& mesh, const std::size_t order)
      : m_time(0.0),
        m_mesh(mesh),
        m_context(mesh, order),
        m_order(order),
        m_A(m_context.dof_handler),
        m_dGA(m_context.dof_handler),
        m_Mprj(m_context.dof_handler),
        m_u0(m_context.dof_handler) {}

  Context& getContext() { return m_context; }
  const Context& getContext() const { return m_context; }

  void setTime(double t) { m_time = t; }
  /// Keep, per cell, the simplexification and reference tables of the force
  /// integrator across time steps (its setCellCache): faster steps, memory
  /// growing with the cells.
  void setCellCache(bool enable) {
    m_cell_cache = enable;
    m_force.reset();
  }

  void assemble() {
    double time = 0.0;
    const bool is_periodic = isPeriodic();

    fe::TrialFunction u(m_context.fe_space);
    fe::TestFunction v(m_context.fe_space);
    fe::FeExpressionConstant<Dim> half(0.5);
    auto gamma = assemble::dg::createPenaltyExpression<Dim>(m_order, 10.0);
    fe::FeExpressionCellConstantNeedNeigh<Dim> bc(
        [](const auto& fe_values, const auto&) {
          return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
        });

    auto force_expr = Physics::force(m_order, time, is_periodic);
    auto u_exact_expr = Physics::exactSolution(m_order, time, is_periodic);

    auto n = fe::normal(m_context.fe_space);
    auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
    auto wf_mass = u * v;
    auto wf_F = force_expr * v;
    auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
    auto wf_SA = gamma * u * v;
    auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
    auto wf_SAn = -(gamma * u * fe::neigh(v));
    auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
    auto wf_F_dirichlet =
        fe::skip<Dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
          return !fe_values.hasFaceNeigh();
        });
    auto wf_rhs_exact = u_exact_expr * v;

    assemble::WeakFormIntegratorSimplexify int_smplx(
        m_mesh, m_context.cell_manager,
        std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
        std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));

    la::Vector rhs_exact(m_context.dof_handler);

    for (HeatIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      const auto ii = m_context.dof_handler.getCellToDof()[cell_id];
      m_A.insertValues(int_smplx.getIntegral(&wf_stiff), ii, ii);
      m_dGA.insertValues(int_smplx.getIntegral(&wf_stiff), ii, ii);
      m_Mprj.insertValues(int_smplx.getIntegral(&wf_mass), ii, ii);
      m_A.insertValues(int_smplx.getIntegral(&wf_IA), ii, ii);
      m_A.insertValues(int_smplx.getIntegral(&wf_IA), ii, ii, la::RowMajor);
      m_dGA.insertValues(int_smplx.getIntegral(&wf_SA), ii, ii);
      m_A.insertValues(int_smplx.getIntegral(&wf_SA), ii, ii);
      rhs_exact.insertValues(int_smplx.getIntegral(&wf_rhs_exact), ii);

      const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
      for (HeatIndex ni = 0; ni < n_neighs; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[cell_id][ni];
        const auto iin = m_context.dof_handler.getCellToDof()[neigh_cell_id];
        m_A.insertValues(int_smplx.getIntegral(&wf_IAn, ni), iin, ii);
        m_A.insertValues(
            int_smplx.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
        m_A.insertValues(int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
        m_dGA.insertValues(int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
      }
    }
    pcout << "Finish assembly" << std::endl;
    m_A.compress();
    m_dGA.compress();
    m_Mprj.compress();
    rhs_exact.compress();
    pcout << "Finish compressing" << std::endl;

    m_time = 0.0;
    {
      la::LinearSolver solver_mass(
          la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
      solver_mass.setOperators(m_Mprj);
      solver_mass.solve(rhs_exact, m_u0);
    }
  }

  const la::SparseMatrix& getStiffnessMatrix() const { return m_A; }
  const la::SparseMatrix& getDgStiffnessMatrix() const { return m_dGA; }
  const la::SparseMatrix& getMassMatrix() const { return m_Mprj; }
  const la::Vector& getInitialCondition() const { return m_u0; }

  ForceFunc getForceFunc() const {
    return [this](HeatReal time, la::Vector& force) {
      evaluateForce(time, force);
    };
  }

  // Integral-based L2 error: int_K (uh - u_exact)^2 via quadrature
  auto computeL2Error(const la::Vector& uh) const {
    return assemble::dg::computeL2Error(
        m_mesh, m_context.cell_manager, m_context.dof_handler, uh,
        Physics::exactSolution(m_order, m_time, isPeriodic()));
  }

  // Matrix-based L2 error: (uh - u_exact)^T M (uh - u_exact)
  auto computeL2ErrorMatrix(const la::Vector& uh) const {
    const auto u_exact = projectExact(m_time);
    return assemble::dg::computeError(
        m_context.dof_handler, uh, u_exact, m_Mprj);
  }

  // DG seminorm error: (uh - u_exact)^T dGA (uh - u_exact)
  auto computeDGError(const la::Vector& uh) const {
    const auto u_exact = projectExact(m_time);
    return assemble::dg::computeError(
        m_context.dof_handler, uh, u_exact, m_dGA);
  }

 private:
  bool isPeriodic() const {
    if constexpr (Dim == 2) {
      return geometry::mesh2d::isPeriodic(m_mesh);
    } else {
      return false;
    }
  }

  la::Vector projectExact(double time) const {
    auto u_exact_expr = Physics::exactSolution(m_order, time, isPeriodic());
    fe::TestFunction v(m_context.fe_space);
    auto wf = u_exact_expr * v;

    assemble::WeakFormIntegratorSimplexify int_smplx(
        m_mesh, m_context.cell_manager, std::tuple(&wf), std::tuple<>());

    la::Vector rhs(m_context.dof_handler);
    for (HeatIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      const auto ii = m_context.dof_handler.getCellToDof()[cell_id];
      rhs.insertValues(int_smplx.getIntegral(&wf), ii);
    }
    rhs.compress();

    la::Vector result(m_context.dof_handler);
    la::LinearSolver solver(
        la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
    solver.setOperators(m_Mprj);
    solver.solve(rhs, result);
    return result;
  }

  // Force forms and their integrator, kept across time steps (see
  // evaluateForce): the integrator points to the forms, which reference the
  // leaves, so all three are members, built in this order.
  struct ForceAssembly {
    using FeSpaceType = typename Context::FeSpaceType;

    explicit ForceAssembly(const HeatDgAssembly& a)
        : v(a.m_context.fe_space),
          gamma(assemble::dg::createPenaltyExpression<Dim>(a.m_order, 10.0)),
          force_expr(Physics::force(a.m_order, a.m_force_time, a.isPeriodic())),
          u_exact_expr(Physics::exactSolution(
              a.m_order, a.m_force_time, a.isPeriodic())),
          n(fe::normal(a.m_context.fe_space)),
          wf_F(force_expr * v),
          wf_F_dirichlet(fe::skip<Dim>(
              u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v))),
              [](const auto& fe_values, const auto&) {
                return !fe_values.hasFaceNeigh();
              })),
          int_smplx(
              a.m_mesh,
              a.m_context.cell_manager,
              std::tuple(&wf_F),
              std::tuple(&wf_F_dirichlet)) {
      int_smplx.setCellCache(a.m_cell_cache);
    }

    fe::TestFunction<FeSpaceType> v;
    fe::FeExpressionCellConstantNeedNeigh<Dim> gamma;
    fe::FeExpressionFunctionWrapper<Dim> force_expr;
    fe::FeExpressionFunctionWrapper<Dim> u_exact_expr;
    fe::FeExpressionFaceNormal<Dim> n;
    decltype(force_expr * v) wf_F;
    fe::FeExpressionSkipper<
        Dim,
        decltype(u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v))))>
        wf_F_dirichlet;
    assemble::WeakFormIntegratorSimplexify<
        MeshType,
        std::tuple<decltype(wf_F)*>,
        std::tuple<decltype(wf_F_dirichlet)*>>
        int_smplx;
  };

  // The force forms and their integrator are built at the first call and
  // reused, reading the time from m_force_time, so that the integrator's cell
  // cache (setCellCache) lasts across time steps.
  void evaluateForce(HeatReal time, la::Vector& force) const {
    if (!m_force) {
      m_force = std::make_unique<ForceAssembly>(*this);
    }
    m_force_time = time;
    auto& int_smplx = m_force->int_smplx;

    force.zero();
    for (HeatIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      const auto ii = m_context.dof_handler.getCellToDof()[cell_id];
      force.insertValues(int_smplx.getIntegral(&m_force->wf_F), ii);
      force.insertValues(int_smplx.getIntegral(&m_force->wf_F_dirichlet), ii);
    }
    force.compress();
  }

  double m_time;
  const MeshType& m_mesh;
  Context m_context;
  const std::size_t m_order;

  la::SparseMatrix m_A;
  la::SparseMatrix m_dGA;
  la::SparseMatrix m_Mprj;
  la::Vector m_u0;

  bool m_cell_cache = false;
  // time read by the force forms, and the forms with their integrator, built
  // at the first evaluateForce
  mutable double m_force_time = 0.0;
  mutable std::unique_ptr<ForceAssembly> m_force;
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_HEAT_HEAT_ASSEMBLY_HPP_
