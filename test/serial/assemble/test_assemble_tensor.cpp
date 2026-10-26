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

// Author: Francesco Daniele <francesco.daniele@polimi.it>

#include <gtest/gtest.h>

#include <filesystem>
#include <iostream>
#include <string>

#include <unsupported/Eigen/SparseExtra>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/dg_utils.hpp"
#include "vulpes/assemble/integrator_gauss.hpp"
#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/fe/fe_spaces/fe_modal_tensor.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/geometry/parallel_mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/la/linear_solver.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/tensor.hpp"
#include "vulpes/la/vector.hpp"
#include "vulpes/polynomials/monomial.hpp"
#include "vulpes/postprocessing/err_order.hpp"
#include "vulpes/postprocessing/project_solution.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/qrule.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/io.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {

TEST(AssembleTest, Test2D_DG_tensor) {
  using real_t = double;
  using index_t = int32_t;
  constexpr std::size_t Dim = 2;

  //
  std::filesystem::path parent_path =
      std::filesystem::path(__FILE__).parent_path();
  const std::string path = parent_path.string() + "/../../data/";
  std::cout << "path" << path << std::endl;
  //

  const auto mesh =
      geometry::mesh2d::read<real_t, index_t>(path + "mesh/Mesh_P_16.vtk");

  // Load tensor from file
  const std::string tensor_path = path + "mesh/TensorField_16cells_Identity.h5";

  la::Tensor D(tensor_path, "/DTI/vector_0");

  const index_t order = 2;
  fe::FeSpaceModalLegendreDQ<Dim> fe_space(order);
  fe::TrialFunction u(fe_space);
  fe::TestFunction v(fe_space);

  // Sigma: expression related to tensor D(x,y,z)
  fe::FeExpressionCellConstantTensor<Dim> sigma(
      [&D](const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>&) {
        return D.getEvaluation<Dim>(fe_values.getCellId());
      });

  // If D(x,y) = I then the assemble of int wf_stiff_ref = int wf_stiff_tensor
  auto wf_stiff_tensor = fe::inner(sigma * fe::grad(u), fe::grad(v));
  auto wf_stiff_ref = fe::inner(fe::grad(u), fe::grad(v));

  assemble::CellManager cell_manager(mesh, fe_space);

  assemble::WeakFormIntegratorQFree int_tensor(
      mesh, cell_manager, std::tuple(&wf_stiff_tensor), std::tuple());
  assemble::WeakFormIntegratorQFree int_ref(
      mesh, cell_manager, std::tuple(&wf_stiff_ref), std::tuple());

  for (index_t cell_id = 0; cell_id < mesh.numCells(); ++cell_id) {
    int_tensor.integrate(cell_id);
    int_ref.integrate(cell_id);

    const double err = (int_tensor.getIntegral(&wf_stiff_tensor) -
                        int_ref.getIntegral(&wf_stiff_ref))
                           .cwiseAbs()
                           .maxCoeff();
    EXPECT_NEAR(err, 0.0, 1e-14);
  }
}

}  // namespace vulpes

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  vulpes::mpi::MpiHandle::init(argc, argv);
  return RUN_ALL_TESTS();
}
