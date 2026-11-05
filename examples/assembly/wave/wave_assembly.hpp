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

// Author: Andrea Cassara <andrea.cassara@mail.polimi.it>
// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// DG assembly class for the wave equation, generic in the mesh type.
// VTK export and convergence output are handled by the calling main file.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_ASSEMBLY_HPP_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#include "examples/assembly/wave/wave_physics.hpp"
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
#include "vulpes/timeintegration/leapfrog.hpp"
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
class WaveDgAssembly {
 public:
  using WaveReal = double;
  using WaveIndex = int32_t;
  using Physics = WavePhysics<Dim>;
  using Context = DGContext<Dim, MeshType>;
  using ForceFunc = timeintegration::LeapfrogSolver::ForceFunc;
  using TestCase = wave_example::TestCase;

  /// The test case must outlive the assembly.
  WaveDgAssembly(
      const MeshType& mesh, const std::size_t order, const TestCase& test_case)
      : m_time(0.0),
        m_mesh(mesh),
        m_context(mesh, order),
        m_order(order),
        m_test_case(test_case),
        m_A(m_context.dof_handler),
        m_dGA(m_context.dof_handler),
        m_Mprj(m_context.dof_handler),
        m_u0(m_context.dof_handler),
        m_v0(m_context.dof_handler) {
    checkFaceTypes();
    const auto& vertexes = m_mesh.getVertexes();
    m_lower = m_upper = vertexes.front();
    for (const auto& vertex : vertexes) {
      m_lower = m_lower.cwiseMin(vertex);
      m_upper = m_upper.cwiseMax(vertex);
    }
  }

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

    fe::TrialFunction u(m_context.fe_space);
    fe::TestFunction v(m_context.fe_space);
    fe::FeExpressionConstant<Dim> half(0.5);
    auto gamma = assemble::dg::createPenaltyExpression<Dim>(m_order, 10.0);
    // The consistency and penalty terms act on interior and Dirichlet faces.
    fe::FeExpressionCellConstantNeedNeigh<Dim> bc(
        [this](const auto& fe_values, const auto&) {
          if (fe_values.hasFaceNeigh()) {
            return -0.5;
          }
          return isDirichletFace(fe_values) ? -1.0 : 0.0;
        });
    fe::FeExpressionCellConstantNeedNeigh<Dim> penalty_factor(
        [this](const auto& fe_values, const auto&) {
          return fe_values.hasFaceNeigh() || isDirichletFace(fe_values) ? 1.0
                                                                        : 0.0;
        });

    auto u_exact_expr = Physics::exactSolution(m_order, time, m_test_case);
    auto v_exact_expr = Physics::exactVelocity(m_order, time, m_test_case);

    auto n = fe::normal(m_context.fe_space);
    auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
    auto wf_mass = u * v;
    auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
    auto wf_SA = penalty_factor * gamma * u * v;
    auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
    auto wf_SAn = -(gamma * u * fe::neigh(v));
    auto wf_u_proj = u_exact_expr * v;
    auto wf_v_proj = v_exact_expr * v;

    assemble::WeakFormIntegratorSimplexify int_smplx(
        m_mesh, m_context.cell_manager,
        std::tuple(&wf_stiff, &wf_mass, &wf_u_proj, &wf_v_proj),
        std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

    la::Vector rhs_u0(m_context.dof_handler);
    la::Vector rhs_v0(m_context.dof_handler);

    for (WaveIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      const auto ii = m_context.dof_handler.getCellToDof()[cell_id];
      m_A.insertValues(int_smplx.getIntegral(&wf_stiff), ii, ii);
      m_dGA.insertValues(int_smplx.getIntegral(&wf_stiff), ii, ii);
      m_Mprj.insertValues(int_smplx.getIntegral(&wf_mass), ii, ii);
      m_A.insertValues(int_smplx.getIntegral(&wf_IA), ii, ii);
      m_A.insertValues(int_smplx.getIntegral(&wf_IA), ii, ii, la::RowMajor);
      m_dGA.insertValues(int_smplx.getIntegral(&wf_SA), ii, ii);
      m_A.insertValues(int_smplx.getIntegral(&wf_SA), ii, ii);
      rhs_u0.insertValues(int_smplx.getIntegral(&wf_u_proj), ii);
      rhs_v0.insertValues(int_smplx.getIntegral(&wf_v_proj), ii);

      const auto n_neighs = m_mesh.getDualMap()[cell_id].size();
      for (WaveIndex ni = 0; ni < n_neighs; ++ni) {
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
    rhs_u0.compress();
    rhs_v0.compress();
    pcout << "Finish compressing" << std::endl;

    m_time = 0.0;
    {
      la::LinearSolver solver_mass(
          la::LinearSolver::PrecondOnly, la::LinearSolver::LU);
      solver_mass.setOperators(m_Mprj);
      solver_mass.solve(rhs_u0, m_u0);
      solver_mass.solve(rhs_v0, m_v0);
    }
  }

  const la::SparseMatrix& getStiffnessMatrix() const { return m_A; }
  const la::SparseMatrix& getMassMatrix() const { return m_Mprj; }
  const la::Vector& getInitialCondition() const { return m_u0; }
  const la::Vector& getInitialVelocity() const { return m_v0; }

  ForceFunc getForceFunc() const {
    return [this](WaveReal time, la::Vector& force) {
      evaluateForce(time, force);
    };
  }

  // Integral-based L2 error: int_K (uh - u_exact)^2 via quadrature
  auto computeL2Error(const la::Vector& uh) const {
    return assemble::dg::computeL2Error(
        m_mesh, m_context.cell_manager, m_context.dof_handler, uh,
        Physics::exactSolution(m_order, m_time, m_test_case));
  }

  // Matrix-based L2 error: (uh - u_exact)^T M (uh - u_exact)
  auto computeL2ErrorMatrix(const la::Vector& uh) const {
    auto u_exact_expr = Physics::exactSolution(m_order, m_time, m_test_case);
    const auto u_exact = project(u_exact_expr);
    return assemble::dg::computeError(
        m_context.dof_handler, uh, u_exact, m_Mprj);
  }

  // Energy norm error: sqrt( (vh - v_exact)^T M (vh - v_exact) +
  //                           (uh - u_exact)^T dGA (uh - u_exact) )
  auto computeEnergyError(const la::Vector& uh, const la::Vector& vh) const {
    auto u_exact_expr = Physics::exactSolution(m_order, m_time, m_test_case);
    auto v_exact_expr = Physics::exactVelocity(m_order, m_time, m_test_case);
    const auto u_exact = project(u_exact_expr);
    const auto v_exact = project(v_exact_expr);
    const double velocity_error =
        assemble::dg::computeError(m_context.dof_handler, vh, v_exact, m_Mprj);
    const double spatial_error =
        assemble::dg::computeError(m_context.dof_handler, uh, u_exact, m_dGA);
    return std::sqrt(
        velocity_error * velocity_error + spatial_error * spatial_error);
  }

 private:
  // L2 projection of an expression on the DG space
  template <typename Expression>
  la::Vector project(Expression& expression) const {
    fe::TestFunction v(m_context.fe_space);
    auto wf = expression * v;

    assemble::WeakFormIntegratorSimplexify int_smplx(
        m_mesh, m_context.cell_manager, std::tuple(&wf), std::tuple<>());

    la::Vector rhs(m_context.dof_handler);
    for (WaveIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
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

    explicit ForceAssembly(const WaveDgAssembly& a)
        : v(a.m_context.fe_space),
          gamma(assemble::dg::createPenaltyExpression<Dim>(a.m_order, 10.0)),
          force_expr(Physics::force(a.m_order, a.m_force_time, a.m_test_case)),
          bc_expr(
              Physics::boundaryData(a.m_order, a.m_force_time, a.m_test_case)),
          n(fe::normal(a.m_context.fe_space)),
          c_squared(
              a.m_test_case.c_propagation_speed *
              a.m_test_case.c_propagation_speed),
          wf_F(force_expr * v),
          wf_F_dirichlet(fe::skip<Dim>(
              c_squared * (bc_expr * (gamma * v - fe::inner(n, fe::grad(v)))),
              [&a](const auto& fe_values, const auto&) {
                return !fe_values.hasFaceNeigh() &&
                       a.isDirichletFace(fe_values);
              })),
          wf_F_neumann(fe::skip<Dim>(
              c_squared * bc_expr * v,
              [&a](const auto& fe_values, const auto&) {
                return !fe_values.hasFaceNeigh() &&
                       !a.isDirichletFace(fe_values);
              })),
          int_smplx(
              a.m_mesh,
              a.m_context.cell_manager,
              std::tuple(&wf_F),
              std::tuple(&wf_F_dirichlet, &wf_F_neumann)) {
      int_smplx.setCellCache(a.m_cell_cache);
    }

    fe::TestFunction<FeSpaceType> v;
    fe::FeExpressionCellConstantNeedNeigh<Dim> gamma;
    fe::FeExpressionFunctionWrapper<Dim> force_expr;
    fe::FeExpressionFunctionWrapper<Dim> bc_expr;
    fe::FeExpressionFaceNormal<Dim> n;
    fe::FeExpressionConstant<Dim> c_squared;
    decltype(force_expr * v) wf_F;
    fe::FeExpressionSkipper<
        Dim,
        decltype(
            c_squared * (bc_expr * (gamma * v - fe::inner(n, fe::grad(v)))))>
        wf_F_dirichlet;
    fe::FeExpressionSkipper<Dim, decltype(c_squared * bc_expr * v)>
        wf_F_neumann;
    assemble::WeakFormIntegratorSimplexify<
        MeshType,
        std::tuple<decltype(wf_F)*>,
        std::tuple<decltype(wf_F_dirichlet)*, decltype(wf_F_neumann)*>>
        int_smplx;
  };

  // The force forms and their integrator are built at the first call and
  // reused, reading the time from m_force_time, so that the integrator's cell
  // cache (setCellCache) lasts across time steps.
  void evaluateForce(WaveReal time, la::Vector& force) const {
    force.zero();
    if (m_test_case.homogeneous) {
      return;
    }
    if (!m_force) {
      m_force = std::make_unique<ForceAssembly>(*this);
    }
    m_force_time = time;
    auto& int_smplx = m_force->int_smplx;

    for (WaveIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);
      const auto ii = m_context.dof_handler.getCellToDof()[cell_id];
      force.insertValues(int_smplx.getIntegral(&m_force->wf_F), ii);
      force.insertValues(int_smplx.getIntegral(&m_force->wf_F_dirichlet), ii);
      force.insertValues(int_smplx.getIntegral(&m_force->wf_F_neumann), ii);
    }
    force.compress();
  }

  void checkFaceTypes() const {
    const auto& faces = m_test_case.face_type;
    if (faces.size() != 4 ||
        faces.find_first_not_of("dnp") != std::string::npos) {
      throw std::invalid_argument(
          "face_type must have 4 characters among d, n, p: " + faces);
    }
    const bool x_periodic = faces[1] == 'p' && faces[3] == 'p';
    const bool y_periodic = faces[0] == 'p' && faces[2] == 'p';
    if ((faces[1] == 'p') != (faces[3] == 'p') ||
        (faces[0] == 'p') != (faces[2] == 'p')) {
      throw std::invalid_argument(
          "periodic conditions must be on opposite faces: " + faces);
    }
    if ((meshPeriod("XPeriod") > 0.0) != x_periodic ||
        (meshPeriod("YPeriod") > 0.0) != y_periodic) {
      throw std::invalid_argument(
          "the mesh and the boundary conditions " + faces +
          " of test case " + std::to_string(m_test_case.id) +
          " disagree on periodicity");
    }
  }

  // Period of the mesh, 0 in a direction that is not periodic
  double meshPeriod(const std::string& key) const {
    const auto& doubles = m_mesh.getMetadata().doubles;
    const auto period = doubles.find(key);
    return period == doubles.end() ? 0.0 : period->second.front();
  }

  // Dirichlet or Neumann condition of a boundary face. With different
  // conditions, the side of the rectangle is found from the center of the face.
  template <typename FeValues>
  bool isDirichletFace(const FeValues& fe_values) const {
    const auto& faces = m_test_case.face_type;
    if (faces.find_first_not_of(faces[0]) == std::string::npos) {
      return faces[0] == 'd';
    }

    const auto cell_id = fe_values.getCellId();
    const auto face_id = fe_values.getFaceId();
    const auto facet_id = m_mesh.getCellToFacetMap()[cell_id][face_id];
    const auto& vertexes = m_mesh.getVertexes();
    geometry::Point<double, 2> center = geometry::Point<double, 2>::Zero();
    const auto& facet_vertices = m_mesh.getFacetToVtxMap()[facet_id];
    for (const auto vertex_id : facet_vertices) {
      center += vertexes[vertex_id];
    }
    center /= facet_vertices.size();

    const double tolerance =
        100.0 * std::numeric_limits<double>::epsilon() *
        std::max({1.0, m_upper[0] - m_lower[0], m_upper[1] - m_lower[1]});
    if (std::abs(center[1] - m_lower[1]) <= tolerance) {
      return faces[0] == 'd';
    }
    if (std::abs(center[0] - m_upper[0]) <= tolerance) {
      return faces[1] == 'd';
    }
    if (std::abs(center[1] - m_upper[1]) <= tolerance) {
      return faces[2] == 'd';
    }
    if (std::abs(center[0] - m_lower[0]) <= tolerance) {
      return faces[3] == 'd';
    }
    throw std::runtime_error(
        "boundary face not on a side of the rectangle: mixed conditions need "
        "a rectangular domain");
  }

  double m_time;
  const MeshType& m_mesh;
  Context m_context;
  const std::size_t m_order;
  const TestCase& m_test_case;
  geometry::Point<double, 2> m_lower;
  geometry::Point<double, 2> m_upper;

  la::SparseMatrix m_A;
  la::SparseMatrix m_dGA;
  la::SparseMatrix m_Mprj;
  la::Vector m_u0;
  la::Vector m_v0;

  bool m_cell_cache = false;
  // time read by the force forms, and the forms with their integrator, built
  // at the first evaluateForce
  mutable double m_force_time = 0.0;
  mutable std::unique_ptr<ForceAssembly> m_force;
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_ASSEMBLY_HPP_
