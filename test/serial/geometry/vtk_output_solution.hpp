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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>

#ifndef VULPES_TEST_SERIAL_GEOMETRY_VTK_OUTPUT_SOLUTION_HPP_
#define VULPES_TEST_SERIAL_GEOMETRY_VTK_OUTPUT_SOLUTION_HPP_

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>

#include "test/serial/geometry/vtk_output_test_mesh.hpp"
#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes::test::vtk_output {

inline constexpr std::size_t kSolutionDim = 2;
inline constexpr int kSolutionOrder = 1;
inline constexpr int32_t kSolutionNel = 4;
inline constexpr std::size_t kSolutionSubmeshMinElems = 4;
inline constexpr double kSolutionFieldTolerance = 1.0e-5;
inline const std::string kSolutionOutputSubdir = "vtk_output/solution";
inline const std::string kSerialSolutionFile = "serial_solution.vtu";
inline const std::string kParallelSolutionFile = "parallel_solution.pvtu";

using SolutionFeSpace = fe::FeSpaceModalLegendreDQ<kSolutionDim>;

// Domain [0,1]x[0,1] triangulated nel x nel, matching the exact solution
// and forcing term used by solveLaplacianDg() below.
inline BaselineMesh makeLaplacianMesh() {
  return geometry::mesh2d::rectangle<double, int32_t>(
      {0.0, 0.0}, {1.0, 1.0}, {kSolutionNel, kSolutionNel}, true);
}

template <typename MeshType>
struct LaplacianDgSolution {
  la::Vector u_h;
  la::Vector u_exact;
};

// Solves a DG Laplacian problem (modal Legendre basis, exact solution
// sin(2*pi*x)*sin(2*pi*y)) matching the weak form in
// examples/assembly/laplacian/MPI/lap_dg_2d_mpi_main.cpp, using CG +
// BlockJacobi for both the main solve and the L2 projection of the exact
// solution, so serial and parallel invocations use the identical numerical
// method. `fe_space`, `dof_handler`, and `cell_manager` are owned by the
// caller (they must outlive any later use, e.g. projectSolutionSubmesh())
// and are expected to be freshly constructed (dofs not yet distributed).
template <typename MeshType>
LaplacianDgSolution<MeshType> solveLaplacianDg(
    MeshType& mesh,
    SolutionFeSpace& fe_space,
    dofs::DofHandler<MeshType>& dof_handler,
    assemble::CellManager<MeshType, SolutionFeSpace>& cell_manager) {
  constexpr std::size_t dim = kSolutionDim;
  using index_t = typename MeshType::index_t;
  const auto order = static_cast<int>(fe_space.order());

  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);
  fe::FeExpressionConstant<dim> half(0.5);
  auto gamma = assemble::dg::createPenaltyExpression<dim>(order, 10.0);
  fe::FeExpressionCellConstantNeedNeigh<dim> bc(
      [](const auto& fe_values, const auto&) {
        return fe_values.hasFaceNeigh() ? -0.5 : -1.0;
      });
  fe::FeExpressionFunctionWrapper<dim> force(
      [](const auto& pt) {
        return 8.0 * M_PI * M_PI * std::sin(2 * M_PI * pt[0]) *
               std::sin(2 * M_PI * pt[1]);
      },
      order + 2);
  fe::FeExpressionFunctionWrapper<dim> u_exact_expr(
      [](const auto& pt) {
        return std::sin(2 * M_PI * pt[0]) * std::sin(2 * M_PI * pt[1]);
      },
      order);

  auto n = fe::normal(fe_space);
  auto wf_stiff = fe::inner(fe::grad(u), fe::grad(v));
  auto wf_mass = u * v;
  auto wf_F = force * v;
  auto wf_IA = bc * fe::inner(n, fe::grad(u)) * v;
  auto wf_SA = gamma * u * v;
  auto wf_IAn = half * fe::inner(n, fe::grad(u)) * fe::neigh(v);
  auto wf_SAn = -(gamma * u * fe::neigh(v));
  auto wf_F_bnd = u_exact_expr * (gamma * v - fe::inner(n, fe::grad(v)));
  auto wf_F_dirichlet =
      fe::skip<dim>(wf_F_bnd, [](const auto& fe_values, const auto&) {
        return !fe_values.hasFaceNeigh();
      });
  auto wf_rhs_exact = u_exact_expr * v;

  dof_handler.distributeDofs(fe_space);
  if constexpr (MeshType::parallel()) {
    dof_handler.renumberMpiSubdomainWise();
  }
  dof_handler.finalize();

  assemble::WeakFormIntegratorSimplexify int_smplx(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass, &wf_F, &wf_rhs_exact),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn, &wf_F_dirichlet));
  assemble::WeakFormIntegratorQFree int_qfree(
      mesh, cell_manager, std::tuple(&wf_stiff, &wf_mass),
      std::tuple(&wf_IA, &wf_SA, &wf_IAn, &wf_SAn));

  la::SparseMatrix A(dof_handler), Mprj(dof_handler);
  la::Vector rhs(dof_handler), x(dof_handler), rhs_exact(dof_handler);

  const index_t n_cells = [&]() -> index_t {
    if constexpr (MeshType::parallel()) {
      return mesh.nOwnedCells();
    } else {
      return mesh.numCells();
    }
  }();

  for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    int_qfree.integrate(cell_id);
    int_smplx.integrate(cell_id);

    const auto ii = dof_handler.getCellToDof()[cell_id];

    A.insertValues(int_qfree.getIntegral(&wf_stiff), ii);
    Mprj.insertValues(int_qfree.getIntegral(&wf_mass), ii);

    A.insertValues(int_qfree.getIntegral(&wf_IA), ii);
    A.insertValues(int_qfree.getIntegral(&wf_IA), ii, la::RowMajor);
    A.insertValues(int_qfree.getIntegral(&wf_SA), ii);

    rhs.insertValues(int_smplx.getIntegral(&wf_F), ii);
    rhs_exact.insertValues(int_smplx.getIntegral(&wf_rhs_exact), ii);
    rhs.insertValues(int_smplx.getIntegral(&wf_F_dirichlet), ii);

    const auto n_neighs = mesh.getDualMap()[cell_id].size();
    for (index_t ni = 0; ni < n_neighs; ++ni) {
      const auto neigh_cell_id = mesh.getDualMap()[cell_id][ni];
      const auto iin = dof_handler.getCellToDof()[neigh_cell_id];
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni), iin, ii);
      A.insertValues(int_smplx.getIntegral(&wf_IAn, ni), ii, iin, la::RowMajor);
      A.insertValues(int_smplx.getIntegral(&wf_SAn, ni), iin, ii);
    }
  }

  A.compress();
  rhs.compress();
  Mprj.compress();
  rhs_exact.compress();

  la::LinearSolver solver(la::LinearSolver::CG, la::LinearSolver::BlockJacobi);
  solver.setTolerances(1e-10, 1e-12, PETSC_DEFAULT, 10000);
  solver.setOperators(A);
  solver.solve(rhs, x);

  la::Vector u_exact(dof_handler);
  la::LinearSolver solver_mass(
      la::LinearSolver::CG, la::LinearSolver::BlockJacobi);
  solver_mass.setTolerances(1e-12, 1e-14, PETSC_DEFAULT, 10000);
  solver_mass.setOperators(Mprj);
  solver_mass.solve(rhs_exact, u_exact);

  return LaplacianDgSolution<MeshType>{std::move(x), std::move(u_exact)};
}

}  // namespace vulpes::test::vtk_output

#endif  // VULPES_TEST_SERIAL_GEOMETRY_VTK_OUTPUT_SOLUTION_HPP_
