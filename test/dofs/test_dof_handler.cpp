// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <gtest/gtest.h>

#include <cstdint>

#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_spaces/fe_lagrange_simplex.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace dofs {

TEST(DofsTest, DofHandlerBasic2D) {
  std::cout << "HI" << std::endl;
  fe::FeSpaceLagrangeCP<2> fe_space(3);
  const auto mesh =
      geometry::mesh2d::rectangle<double, int64_t>({0., 0}, {1., 1.}, {2, 2});
  DofHandler<geometry::Mesh2D<double, int64_t>> dof_handler(mesh);

  dof_handler.distributeDofs(fe_space);

  std::cout << "HI" << std::endl;
}

TEST(DofsTest, DofHandlerBasic3D) {
  for (std::size_t order = 1; order <= 2; ++order) {
    for (int64_t n_el = 2; n_el <= 16; n_el *= 2) {
      for (bool use_tetra_elems : {false}) {
        // Start timing
        auto start = std::chrono::high_resolution_clock::now();

        // Initialize finite element space with current order
        fe::FeSpaceLagrangeCP<3> fe_space(order);

        // Create mesh based on current n_el
        auto mesh = geometry::mesh3d::rect_cuboid<double, int64_t>(
            {0., 0., 0.}, {1., 1., 1.}, {n_el, n_el, n_el}, use_tetra_elems);

        // Initialize and distribute degrees of freedom
        DofHandler<geometry::Mesh3D<double, int64_t>> dof_handler(mesh);
        dof_handler.distributeDofs(fe_space);

        // Stop timing
        auto end = std::chrono::high_resolution_clock::now();
        std::chrono::duration<double> elapsed = end - start;

        // Output elapsed time
        std::cout << "Order: " << order << ", n_el: " << n_el
                  << ", use_tetra: " << use_tetra_elems
                  << ", Time elapsed: " << elapsed.count() << " seconds\n";
        std::cout << "DoFs" << dof_handler.ndofs() << std::endl;
      }
    }
  }
  Profiler::print();
}

}  // namespace dofs
}  // namespace vulpes
