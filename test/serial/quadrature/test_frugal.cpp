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
#include <utility>
#include <vector>

#include "vulpes/geometry/mapping.hpp"
#include "vulpes/quadrature/frugal.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace qfree {

using real_t = double;
using index_t = uint32_t;

TEST(QuadratureTest, FrugalVandermondeDecomposition2D) {
  {
    const std::tuple[Q, R, pts] =
        internal::vandermondeDecomposition<double, 2>(1);
    Eigen::MatrixXd Qex(3, 3);
    Qex << -7.7459666924148318e-01, -6.3245553203367610e-01,
        -4.8909213260706887e-17, 4.4721359549995798e-01,
        -5.4772255750516619e-01, -7.0710678118654757e-01,
        4.4721359549995798e-01, -5.4772255750516607e-01, 7.0710678118654746e-01;
    Eigen::MatrixXd Rex(3, 3);
    Rex << -1.2909944487358056e+00, -2.5819888974716099e-01,
        -7.7459666924148318e-01, 0.0000000000000000e+00,
        -1.2649110640673518e+00, -6.3245553203367599e-01,
        0.0000000000000000e+00, 0.0000000000000000e+00, -8.1649658092772592e-01;
    Eigen::MatrixXd ptsex(2, 3);
    ptsex << -5.7735026918962573e-01, 5.7735026918962573e-01,
        5.7735026918962573e-01, -5.7735026918962573e-01, 5.7735026918962573e-01,
        -5.7735026918962573e-01;
    EXPECT_LT((Qex - Q).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((Rex - R).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((ptsex - pts).cwiseAbs().maxCoeff(), 1e-12);
  }
}

TEST(QuadratureTest, FrugalQpts) {
  constexpr double PHI1 = .525731112119133606;
  constexpr double PHI2 = .850650808352039932;
  constexpr std::size_t Dim = 3;
  using Point = Eigen::Vector<double, Dim>;
  std::vector<Point> ico_vtxs = {
      {-PHI1, 0.0, PHI2}, {PHI1, 0.0, PHI2},   {-PHI1, 0.0, -PHI2},
      {PHI1, 0.0, -PHI2}, {0.0, PHI2, PHI1},   {0.0, PHI2, -PHI1},
      {0.0, -PHI2, PHI1}, {0.0, -PHI2, -PHI1}, {PHI2, PHI1, 0.0},
      {-PHI2, PHI1, 0.0}, {PHI2, -PHI1, 0.0},  {-PHI2, -PHI1, 0.0}};
  for (auto& pt : ico_vtxs) {
    pt.array() += 0.5;
  }

  datastructure::CrsMapUncompressed<int32_t> ico_faces = {
      {0, 4, 1},  {0, 9, 4},  {9, 5, 4},  {4, 5, 8},  {4, 8, 1},
      {8, 10, 1}, {8, 3, 10}, {5, 3, 8},  {5, 2, 3},  {2, 7, 3},
      {7, 10, 3}, {7, 6, 10}, {7, 11, 6}, {11, 0, 6}, {0, 1, 6},
      {6, 1, 10}, {9, 0, 11}, {9, 11, 2}, {9, 2, 5},  {7, 2, 11}};
  geometry::Cell3D<double, int32_t> cell(ico_faces, ico_vtxs);
  geometry::CartesianMapping<double, Dim> map(cell.bbox());

  const auto [vints_real, fints_real] =
      integrateMonomialsQuadratureFree3D<true, false>(cell, 1);

  for (int i = 0; i < cell.vtxs().cols(); ++i) {
    map.transformInv_({&cell.vtxs()(0, i), Dim});
  }

  const auto [vints_ref, fints_ref] =
      integrateMonomialsQuadratureFree3D<true, false>(cell, 1);
  datastructure::SimplexDataView<Dim, true, double, int32_t> vints_view(
      vints_ref.begin(), vints_ref.dim());
  auto qrule = computeFrugalQuadrature<double, int32_t, Dim>(vints_view);

  for (auto& pt : qrule.nodes) {
    Eigen::Map<Eigen::Vector<double, Dim>> pt_map(pt.point.data());
    std::cout << "pt" << pt_map.transpose() << std::endl;
    std::cout << "w-" << pt.weight << std::endl;
    map.transform_(pt_map);
    pt.weight *= map.jacobianDet({});
    std::cout << "pt" << pt_map.transpose() << std::endl;
    std::cout << "weight" << map.jacobianDet({}) << std::endl;
  }

  for (std::size_t l = 0; l < vints_view.numel(); ++l) {
    const auto ijk = monomial::getMonomial3D<int32_t>(l);
    double integral = 0.0;
    for (const auto& pt : qrule.nodes) {
      integral += pt.weight * vmath::pow(pt.point[0], ijk[0]) *
                  vmath::pow(pt.point[1], ijk[1]) *
                  vmath::pow(pt.point[2], ijk[2]);
    }
    std::cout << "l" << l << " i" << ijk[0] << " j" << ijk[1] << " k" << ijk[2]
              << " " << std::flush;
    std::cout << vints_real(ijk[0], ijk[1], ijk[2]) << " " << integral << std::endl;
  }
}

}  // namespace qfree
}  // namespace vulpes
