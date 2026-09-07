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

// Author: Francesco Barrale <francesco.barrale@mail.polimi.it>
// Author: Nicola De March <nicola.demarch@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Samuele Vincenzo Angelone <samuelevincenzo.angelone@mail.polimi.it>

// DG assembly class for the wave equation, generic in dimension and mesh type.
// VTK export and convergence output are handled by the calling main file.

#ifndef VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_ASSEMBLY_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_ASSEMBLY_HPP_

#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <tuple>
#include <unordered_map>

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
#include "vulpes/timeintegration/leapfrog.hpp"
#include "vulpes/utils/pcout.hpp"
#include "wave_physics.hpp"

using namespace vulpes;

enum class FaceType { Dirichlet, Neumann, Interior };

enum class BcType { Periodic, Mixed };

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

  WaveDgAssembly(
      const MeshType& mesh,
      const std::size_t order,
      const double c,
      unsigned test_number)
      : m_time(0.0),
        m_mesh(enforcePeriodicBoundaryConditions(mesh, test_number)),
        m_context(m_mesh, order),
        m_order(order),
        m_A(m_context.dof_handler),
        m_dGA(m_context.dof_handler),
        m_Mprj(m_context.dof_handler),
        m_u0(m_context.dof_handler),
        m_v0(m_context.dof_handler),
        m_c(c),
        m_test_number(test_number) {}

  Context& getContext() { return m_context; }
  const Context& getContext() const { return m_context; }

  void setTime(double t) { m_time = t; }

  MeshType enforcePeriodicBoundaryConditions(
      const MeshType& mesh, unsigned test_number) {
    // NOTE: this function will probably be refactored for optimization purposes

    // This function is useless...

    if constexpr (Dim == 2) {
      if (geometry::mesh2d::isPeriodic(mesh)) {
        return mesh;
      }
    }

    // Fetch the test case details
    const auto& test_case = test_cases::get_test_case(test_number);
    const bool bottom = test_case.face_type[0] == 'p';
    const bool right = test_case.face_type[1] == 'p';
    const bool top = test_case.face_type[2] == 'p';
    const bool left = test_case.face_type[3] == 'p';

    const bool vertical = bottom && top;
    const bool horizontal = left && right;
    const bool vertical_only = vertical && !horizontal;
    const bool horizontal_only = horizontal && !vertical;
    const bool biperiodic = vertical && horizontal;

    if (!vertical_only && !horizontal_only && !biperiodic) {
      if (bottom || right || top || left) {
        std::cerr << "Warning: Inconsistent periodic boundary conditions "
                     "specified for test case "
                  << test_number << ". No periodicity will be enforced."
                  << std::endl;
        std::exit(-1);
      }
      return mesh;
    }

    // The custom manual remap is only valid for a single periodic axis.
    // For a fully two-directional periodic mesh, the library's periodic
    // topology closure is the safe approach; here we keep the manual path
    // limited to the vertical-only or horizontal-only cases requested by the
    // user.
    if (biperiodic) {
      return mesh;
    }

    const auto vertices = mesh.getVertexes();
    const auto cell_to_vtx = mesh.getCellToVtxMap();
    const double tol = 1e-12;
    std::map<int, int> merge_map;

    const double x_min = 0.0;
    const double x_max = 1.0;
    const double y_min = 0.0;
    const double y_max = 1.0;

    if (vertical_only) {
      std::map<double, int> top_by_x;
      for (int vid = 0; vid < static_cast<int>(vertices.size()); ++vid) {
        const auto& p = vertices[vid];
        if (std::abs(p[1] - y_max) < tol) {
          top_by_x[p[0]] = vid;
        }
      }

      for (int vid = 0; vid < static_cast<int>(vertices.size()); ++vid) {
        const auto& p = vertices[vid];
        if (std::abs(p[1] - y_min) < tol) {
          auto it = top_by_x.lower_bound(p[0]);
          if (it != top_by_x.end() && std::abs(it->first - p[0]) < tol) {
            merge_map[it->second] = vid;
          }
        }
      }
    }

    if (horizontal_only) {
      std::map<double, int> right_by_y;
      for (int vid = 0; vid < static_cast<int>(vertices.size()); ++vid) {
        const auto& p = vertices[vid];
        if (std::abs(p[0] - x_max) < tol) {
          right_by_y[p[1]] = vid;
        }
      }

      for (int vid = 0; vid < static_cast<int>(vertices.size()); ++vid) {
        const auto& p = vertices[vid];
        if (std::abs(p[0] - x_min) < tol) {
          auto it = right_by_y.lower_bound(p[1]);
          if (it != right_by_y.end() && std::abs(it->first - p[1]) < tol) {
            merge_map[it->second] = vid;
          }
        }
      }
    }

    std::vector<bool> keep(vertices.size(), true);
    for (const auto& [from, to] : merge_map) {
      keep[from] = false;
    }

    std::vector<typename MeshType::SelfPoint> new_vertices;
    std::unordered_map<int, int> old_to_new;
    int new_id = 0;

    for (int vid = 0; vid < static_cast<int>(vertices.size()); ++vid) {
      if (keep[vid]) {
        old_to_new[vid] = new_id;
        new_vertices.push_back(vertices[vid]);
        ++new_id;
      }
    }

    for (const auto& [from, to] : merge_map) {
      const int resolved_from = from;
      const int resolved_to = to;
      const auto it = old_to_new.find(resolved_to);
      if (it != old_to_new.end()) {
        old_to_new[resolved_from] = it->second;
      }
    }

    datastructure::CrsMapUncompressed<typename MeshType::index_t>
        new_cell_to_vtx;
    new_cell_to_vtx.resize(cell_to_vtx.size());

    for (int cid = 0; cid < static_cast<int>(cell_to_vtx.size()); ++cid) {
      const auto row = cell_to_vtx.getRow(cid);
      for (int k = 0; k < row.size(); ++k) {
        const int old_vid = row[k];
        const int resolved_vid =
            merge_map.count(old_vid) ? merge_map.at(old_vid) : old_vid;
        const int new_vid = old_to_new.at(resolved_vid);
        new_cell_to_vtx.getRow(cid).push_back(new_vid);
      }
    }

    MeshType remapped_mesh(
        new_vertices,
        new_cell_to_vtx.template compress<typename MeshType::index_t>());
    remapped_mesh.getMetadata() = mesh.getMetadata();
    return remapped_mesh;
  }

  void assemble() {
    double time = 0.0;
    const bool is_periodic = isPeriodic();
    const auto test_case = test_cases::get_test_case(m_test_number);
    const auto bc_type = getBcType(test_case.face_type);

    fe::TrialFunction u(m_context.fe_space);
    fe::TestFunction v(m_context.fe_space);
    fe::FeExpressionConstant<Dim> half(0.5);
    auto gamma = assemble::dg::createPenaltyExpression<Dim>(m_order, 10.0);

    // For Neumann boundary faces the DG flux penalty must vanish. In the mixed
    // case, the boundary type is checked face-by-face.
    // const bool is_neumann_bc = (bc_type == BcType::Neumann);
    fe::FeExpressionCellConstantNeedNeigh<Dim> bc(
        [this, bc_type](const auto& fe_values, const auto&) {
          if (fe_values.hasFaceNeigh()) {
            return -0.5;  // Interior face
          } else {
            return this->getFaceType(
                       fe_values.getCellId(), fe_values.getFaceId()) ==
                           FaceType::Dirichlet
                       ? -1.0
                       : 0.0;
          }
          // return is_neumann_bc ? 0.0 : -1.0;
        });

    // Fetch expressions for exact solution and exact velocity
    auto u_exact_expr = Physics::exactSolution(
        m_order, time, is_periodic,
        m_test_number);  // Used also for Dirichlet BCs
    auto v_exact_expr =
        Physics::exactVelocity(m_order, time, is_periodic, m_test_number);

    // Components for DG integrals
    auto n = fe::normal(m_context.fe_space);
    auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
    auto wf_mass = u * v;
    auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;

    // For mixed BCs the penalty acts only on interior and Dirichlet faces.
    fe::FeExpressionCellConstantNeedNeigh<Dim> penalty_factor(
        [this, bc_type](const auto& fe_values, const auto&) {
          if (fe_values.hasFaceNeigh()) {
            return 1.0;
          } else {
            return this->getFaceType(
                       fe_values.getCellId(), fe_values.getFaceId()) ==
                           FaceType::Dirichlet
                       ? 1.0
                       : 0.0;
          }
          // return is_neumann_bc ? 0.0 : 1.0;
        });

    auto wf_SA = penalty_factor * gamma * u * v;
    auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
    auto wf_SAn = -(gamma * u * fe::neigh(v));

    // Use L2 scalar product to project the initial conditions
    auto wf_u_proj = u_exact_expr * v;
    auto wf_v_proj = v_exact_expr * v;

    // Build the rhs for the initial conditions
    la::Vector rhs_u0(m_context.dof_handler);
    la::Vector rhs_v0(m_context.dof_handler);

    assemble::WeakFormIntegratorSimplexify int_smplx(
        m_mesh, m_context.cell_manager,
        std::tuple(&wf_stiff, &wf_mass, &wf_u_proj, &wf_v_proj),
        std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

    for (WaveIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
      int_smplx.integrate(cell_id);  // Compute integrals for this cell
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

    // Obtain L2 projections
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
  const la::SparseMatrix& getDgStiffnessMatrix() const { return m_dGA; }
  const la::SparseMatrix& getMassMatrix() const { return m_Mprj; }
  const la::Vector& getInitialCondition() const { return m_u0; }
  const la::Vector& getInitialVelocity() const { return m_v0; }
  const double& getWaveSpeed() const { return m_c; }

  double evaluateExactSolution(double x, double y, double time) const {
    return test_cases::get_test_case(m_test_number).exact_solution(x, y, time);
  }

  ForceFunc getForceFunc() const {
    return [this](WaveReal time, la::Vector& force) {
      evaluateForce(time, force);
    };
  }

  // Integral-based L2 error: int_K (uh - u_exact)^2 via quadrature
  auto computeL2Error(const la::Vector& uh) const {
    return assemble::dg::computeL2Error(
        m_mesh, m_context.cell_manager, m_context.dof_handler, uh,
        Physics::exactSolution(m_order, m_time, isPeriodic(), m_test_number));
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

  // Energy norm error: sqrt( (vh - v_exact)^T M (vh - v_exact) +
  //                           (uh - u_exact)^T dGA (uh - u_exact) )
  auto computeEnergyError(const la::Vector& uh, const la::Vector& vh) const {
    const auto u_exact = projectExact(m_time);
    const auto v_exact =
        projectExactVelocity(m_time);  // o una proiezione simile

    const double vel_err =
        assemble::dg::computeError(m_context.dof_handler, vh, v_exact, m_Mprj);

    const double spatial_err =
        assemble::dg::computeError(m_context.dof_handler, uh, u_exact, m_dGA);

    return std::sqrt(vel_err * vel_err + spatial_err * spatial_err);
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
    auto u_exact_expr =
        Physics::exactSolution(m_order, time, isPeriodic(), m_test_number);
    fe::TestFunction v(m_context.fe_space);
    auto wf = u_exact_expr * v;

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

  la::Vector projectExactVelocity(double time) const {
    auto v_exact_expr =
        Physics::exactVelocity(m_order, time, isPeriodic(), m_test_number);
    fe::TestFunction v(m_context.fe_space);
    auto wf = v_exact_expr * v;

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

  void evaluateForce(WaveReal time, la::Vector& force) const {
    fe::TestFunction v(m_context.fe_space);
    const auto test_case = test_cases::get_test_case(m_test_number);
    const auto bc_type = getBcType(test_case.face_type);
    auto force_expr =
        Physics::force(m_order, time, isPeriodic(), m_test_number);
    auto wf_F = force_expr * v;

    force.zero();
    switch (bc_type) {
      case BcType::Periodic: {
        assemble::WeakFormIntegratorSimplexify int_smplx(
            m_mesh, m_context.cell_manager, std::tuple(&wf_F), std::tuple<>());
        for (WaveIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
          int_smplx.integrate(cell_id);
          const auto ii = m_context.dof_handler.getCellToDof()[cell_id];
          force.insertValues(int_smplx.getIntegral(&wf_F), ii);
        }
        break;
      }
      case BcType::Mixed: {
        auto gamma = assemble::dg::createPenaltyExpression<Dim>(m_order, 10.0);
        auto u_exact_expr = Physics::get_boundary_condition(
            m_order, time, isPeriodic(), m_test_number);
        auto g_neumann = Physics::get_boundary_condition(
            m_order, time, isPeriodic(), m_test_number);
        auto n = fe::normal(m_context.fe_space);
        const fe::FeExpressionConstant<Dim> c_squared(m_c * m_c);

        auto wf_F_dirichlet_bnd =
          c_squared *
          (u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v))));
        auto wf_F_dirichlet = fe::skip<Dim>(
            wf_F_dirichlet_bnd, [this](const auto& fe_values, const auto&) {
              if (fe_values.hasFaceNeigh()) {
                return false;
              }
              return this->getFaceType(
                         fe_values.getCellId(), fe_values.getFaceId()) ==
                     FaceType::Dirichlet;
            });

        auto wf_F_neumann_bnd = c_squared * g_neumann * v;
        auto wf_F_neumann = fe::skip<Dim>(
            wf_F_neumann_bnd, [this](const auto& fe_values, const auto&) {
              if (fe_values.hasFaceNeigh()) {
                return false;
              }
              return this->getFaceType(
                         fe_values.getCellId(), fe_values.getFaceId()) ==
                     FaceType::Neumann;
            });

        assemble::WeakFormIntegratorSimplexify int_smplx(
            m_mesh, m_context.cell_manager, std::tuple(&wf_F),
            std::tuple(&wf_F_dirichlet, &wf_F_neumann));
        for (WaveIndex cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
          int_smplx.integrate(cell_id);
          const auto ii = m_context.dof_handler.getCellToDof()[cell_id];
          force.insertValues(int_smplx.getIntegral(&wf_F), ii);
          force.insertValues(int_smplx.getIntegral(&wf_F_dirichlet), ii);
          force.insertValues(int_smplx.getIntegral(&wf_F_neumann), ii);
        }
        break;
      }
    }
    force.compress();
  }

  FaceType getFaceType(WaveIndex cell_id, WaveIndex face_id) const {
    const auto neigh_info =
        m_context.cell_manager.findCellNeigh(cell_id, face_id);
    if (neigh_info.have_neigh) {
      return FaceType::Interior;
    }

    const auto facet_id = m_mesh.getCellToFacetMap()[cell_id][face_id];
    const auto& facet_vertices = m_mesh.getFacetToVtxMap()[facet_id];
    const auto& vertexes = m_mesh.getVertexes();

    Eigen::Vector<double, 2> face_center = Eigen::Vector<double, 2>::Zero();
    for (const auto vertex_id : facet_vertices) {
      face_center += vertexes[vertex_id];
    }
    face_center /= facet_vertices.size();

    double x_min = vertexes.front()[0];
    double x_max = x_min;
    double y_min = vertexes.front()[1];
    double y_max = y_min;
    for (const auto& vertex : vertexes) {
      x_min = std::min(x_min, vertex[0]);
      x_max = std::max(x_max, vertex[0]);
      y_min = std::min(y_min, vertex[1]);
      y_max = std::max(y_max, vertex[1]);
    }

    const double tolerance = 100.0 * std::numeric_limits<double>::epsilon() *
                             std::max({1.0, x_max - x_min, y_max - y_min});
    std::size_t side = 0;
    if (std::abs(face_center[1] - y_min) <= tolerance) {
      side = 0;  // bottom
    } else if (std::abs(face_center[0] - x_max) <= tolerance) {
      side = 1;  // right
    } else if (std::abs(face_center[1] - y_max) <= tolerance) {
      side = 2;  // top
    } else if (std::abs(face_center[0] - x_min) <= tolerance) {
      side = 3;  // left
    } else {
      std::cerr << "Unable to identify boundary side for facet " << facet_id
                << "." << std::endl;
      std::exit(-1);
    }

    const auto& boundary_conditions =
        test_cases::get_test_case(m_test_number).face_type;
    if (boundary_conditions.size() != 4) {
      std::cerr << "A 2D square boundary-condition string must have size 4."
                << std::endl;
      std::exit(-1);
    }

    switch (boundary_conditions[side]) {
      case 'd':
        return FaceType::Dirichlet;
      case 'n':
        return FaceType::Neumann;
      default:
        std::cerr << "Invalid boundary-condition character. Use d, n."
                  << std::endl;
        std::exit(-1);
    }
  }

  BcType getBcType(const std::string& face_type) const {
    if (face_type.size() != 4) {
      std::cerr << "A 2D square boundary-condition string must have size 4."
                << std::endl;
      std::exit(-1);
    }

    if (face_type == "pppp") {
      return BcType::Periodic;
    } else {
      return BcType::Mixed;
    }
  }

  double m_time;
  MeshType m_mesh;
  Context m_context;
  const std::size_t m_order;

  la::SparseMatrix m_A;
  la::SparseMatrix m_dGA;
  la::SparseMatrix m_Mprj;
  la::Vector m_u0;
  la::Vector m_v0;
  const double m_c;
  unsigned m_test_number;
};

#endif  // VULPES_EXAMPLES_ASSEMBLY_WAVE_WAVE_ASSEMBLY_HPP_
