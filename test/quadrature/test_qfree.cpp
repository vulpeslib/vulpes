// ------------------------------------------------------------------------------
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
// ------------------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <gtest/gtest.h>

#include "vulpes/quadrature/qfree.hpp"

namespace vulpes {
namespace qfree {

namespace {
constexpr double area_ints_ex[10][10] = {
    {2.500000000000000e+00, -8.333333333333334e-01, 8.333333333333333e-01,
     -5.000000000000000e-01, 5.000000000000000e-01, -3.571428571428572e-01,
     3.571428571428572e-01, -2.777777777777778e-01, 2.777777777777777e-01,
     -2.272727272727273e-01},
    {8.333333333333333e-01, -2.083333333333333e-01, 2.500000000000000e-01,
     -1.250000000000000e-01, 1.428571428571429e-01, -8.928571428571429e-02,
     9.920634920634921e-02, -6.944444444444445e-02, 7.575757575757576e-02,
     -5.681818181818182e-02},
    {9.375000000000000e-01, -4.375000000000000e-01, 3.819444444444444e-01,
     -2.708333333333333e-01, 2.470238095238095e-01, -1.967592592592592e-01,
     1.835317460317460e-01, -1.546717171717172e-01, 1.462542087542087e-01,
     -1.274766899766900e-01},
    {6.874999999999999e-01, -3.333333333333333e-01, 2.767857142857143e-01,
     -2.008928571428571e-01, 1.775793650793651e-01, -1.438492063492063e-01,
     1.312229437229437e-01, -1.120580808080808e-01, 1.041666666666667e-01,
     -9.178321678321678e-02},
    {8.020833333333333e-01, -4.717261904761905e-01, 3.809523809523809e-01,
     -2.996031746031745e-01, 2.594246031746031e-01, -2.207341269841270e-01,
     1.979617604617604e-01, -1.750679875679876e-01, 1.603778166278166e-01,
     -1.451777389277389e-01},
    {7.812500000000000e-01, -4.827008928571428e-01, 3.833912037037037e-01,
     -3.062375992063492e-01, 2.624684343434343e-01, -2.252529010341510e-01,
     2.005329739704740e-01, -1.783914869852370e-01, 1.624902874902875e-01,
     -1.477545891608392e-01},
    {9.388950892857142e-01, -6.307353670634920e-01, 5.056113591269841e-01,
     -4.153899485930735e-01, 3.577713519119769e-01, -3.118702044483295e-01,
     2.784134578219399e-01, -2.502460646991897e-01, 2.283070661976912e-01,
     -2.091712285875889e-01},
    {1.049262152777778e+00, -7.315538194444443e-01, 5.876144255050504e-01,
     -4.873540088383838e-01, 4.200007891414141e-01, -3.677691665972916e-01,
     3.283372443528694e-01, -2.959204424048174e-01, 2.699375149972576e-01,
     -2.477715681989579e-01},
    {1.296223958333333e+00, -9.450165719696968e-01, 7.688012941919191e-01,
     -6.467848557692307e-01, 5.612896218364968e-01, -4.953213019619270e-01,
     4.441632586163836e-01, -4.023370547956945e-01, 3.681246996580942e-01,
     -3.391134183208003e-01},
    {1.560546875000000e+00, -1.168752959280303e+00, 9.580852090617715e-01,
     -8.120917168768731e-01, 7.073629495504494e-01, -6.265711827235263e-01,
     5.630773752901509e-01, -5.112212740027537e-01, 4.684104615231259e-01,
     -4.321662020617734e-01}};
}

TEST(QFreeTest, QFree2DSpaceQTest) {
  using real_t = double;
  using index_t = uint32_t;
  constexpr index_t max_deg = 1;

  Cell2D<real_t, index_t> cell;
  cell.vtxs.resize(2, 3);
  cell.vtxs << .5, -1, 1.5, 1, -1, -1;
  std::cout << cell.vtxs << std::endl;

  const auto [area_ints_raw, edge_ints_raw] =
      quadratureFree2D<true, real_t, index_t>(cell, max_deg);

  using Matrix =
      const Eigen::Matrix<real_t, max_deg + 1, max_deg + 1, Eigen::RowMajor>;
  Eigen::Map<Matrix> area_ints(area_ints_raw.data());
  std::cout << area_ints << std::endl;

  std::cout << std::endl;
  std::cout << std::endl;
  for (uint32_t k = 0; k < 3; ++k) {
    Eigen::Map<Matrix> edge_ints(edge_ints_raw.data() +
                                 (max_deg + 1) * (max_deg + 1) * k);
    std::cout << edge_ints << std::endl;
    std::cout << std::endl;
  }
  std::cout << std::endl;
  std::cout << std::endl;

  for (uint32_t i = 0; i < max_deg; ++i) {
    for (uint32_t j = 0; j < max_deg; ++j) {
      ASSERT_NEAR(area_ints(i, j), area_ints_ex[i][j], 1e-10);
      // ASSERT_NEAR(edge_ints[i * (max_deg + 1) + j], 0.0, 1e-14);
      // ASSERT_NEAR(edge_ints[i * (max_deg + 1) + j], 0.0, 1e-14);
      // ASSERT_NEAR(area_ints[i * (max_deg + 1) + j], 0.0, 1e-14);
    }
  }
}
}  // namespace qfree
}  // namespace vulpes