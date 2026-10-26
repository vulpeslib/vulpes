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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <set>
#include <vector>

#include <tetgen.h>
#include <triangle.h>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/vmath.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace vulpes {
namespace geometry {

TEST(GeometryTest, TriangulationTriangle) {
  vulpes::geometry::Cell2D<double> cell;
  cell.vtxs().resize(2, 3);
  cell.vtxs().col(0) = Eigen::Vector2d{0., 0.};
  cell.vtxs().col(1) = Eigen::Vector2d{3., 0.5};
  cell.vtxs().col(2) = Eigen::Vector2d{2., 0.5};

  geometry::Simplexify<2> triangulation(cell);

  // check that the triangulation is the original triangle
  EXPECT_EQ(triangulation.getNumPoints(), 3);
  EXPECT_EQ(triangulation.getNumSimplexes(), 1);
  EXPECT_EQ(triangulation.getPointList(), cell.vtxs());
  EXPECT_EQ(triangulation.getSimplexesList(), (Eigen::Vector3i{0, 1, 2}));
  for (Eigen::Index fi = 0; fi < cell.nfaces(); ++fi) {
    EXPECT_EQ(
        triangulation.getSubsimplexesListFacet(fi),
        (Eigen::Vector2i{fi, (fi + 1) % 3}));
  }
}

TEST(GeometryTest, TriangulationSurface) {
  vulpes::geometry::Cell2D<double> cell;
  cell.vtxs().resize(2, 10);
  cell.vtxs().col(0) = Eigen::Vector2d{4.23, 6.45};
  cell.vtxs().col(1) = Eigen::Vector2d{0.71, 0.87};
  cell.vtxs().col(2) = Eigen::Vector2d{6.02, 5.44};
  cell.vtxs().col(3) = Eigen::Vector2d{9.63, 3.83};
  cell.vtxs().col(4) = Eigen::Vector2d{7.91, 5.28};
  cell.vtxs().col(5) = Eigen::Vector2d{9.78, 7.99};
  cell.vtxs().col(6) = Eigen::Vector2d{7.78, 8.70};
  cell.vtxs().col(7) = Eigen::Vector2d{5.68, 9.25};
  cell.vtxs().col(8) = Eigen::Vector2d{5.48, 7.15};
  cell.vtxs().col(9) = Eigen::Vector2d{4.37, 8.91};

  geometry::Simplexify<2> triangulation(cell);

  // check that the surface is made by segments with the original vertices
  for (Eigen::Index fi = 0; fi < cell.nfaces(); ++fi) {
    EXPECT_EQ(
        triangulation.getSubsimplexesListFacet(fi),
        (Eigen::Vector2i{fi, (fi + 1) % cell.nfaces()}));
    EXPECT_EQ(triangulation.getPointList().col(fi), cell.vtxs().col(fi));
  }
}

TEST(GeometryTest, TetrahedralizeTetrahedron) {
  using Point = Mesh3D<double, int>::SelfPoint;
  std::vector<Point> vtxs = {
      {0., 0., 0.}, {.2, 3., 4.}, {5., .5, 5.}, {3., 6., .4}};
  datastructure::CrsMapUncompressed<int32_t> faces = {
      {0, 2, 1}, {0, 1, 3}, {0, 3, 2}, {1, 2, 3}};
  geometry::Cell3D<double, int32_t> cell(faces, vtxs);

  geometry::Simplexify<3> triangulation(cell, true);

  // check that the triangulation is the original tetrahedron
  EXPECT_EQ(triangulation.getNumPoints(), 4);
  EXPECT_EQ(triangulation.getNumSimplexes(), 1);
  EXPECT_EQ(triangulation.getPointList(), cell.vtxs());
  EXPECT_EQ(triangulation.getSimplexesList(), (Eigen::Vector4i{0, 1, 2, 3}));
  for (Eigen::Index fi = 0; fi < cell.nfaces(); ++fi) {
    const auto face = faces[fi];
    const auto facetri = triangulation.getSubsimplexesListFacet(fi);
    EXPECT_EQ(facetri, (Eigen::Vector3i{face[0], face[1], face[2]}));
  }
}

namespace internal {
bool arePointsCoplanarSVD(
    const Eigen::Matrix3Xd& pointMatrix, double tolerance = 1e-10) {
  // Calculate the centroid
  Eigen::Vector3d centroid = pointMatrix.rowwise().mean();

  // Create the centered data matrix
  Eigen::Matrix3Xd centered = pointMatrix.colwise() - centroid;

  // Perform SVD
  Eigen::JacobiSVD<Eigen::MatrixXd> svd(
      centered.transpose(), Eigen::ComputeThinV | Eigen::ComputeThinU);
  Eigen::VectorXd singularValues = svd.singularValues();

  // If the smallest singular value is close to zero relative to the largest,
  // the points are coplanar
  const double ratio = singularValues(2) / singularValues(0);

  return ratio < tolerance;
}
}  // namespace internal

TEST(GeometryTest, TetrahedralizeSurface) {
  using Point = Mesh3D<double, int>::SelfPoint;
  const std::vector<Point> vtxs = {
      {1.0556786197845264e+01, 1.3210727116318314e+01, 6.0112767316069791e+00},
      {1.1202742825280332e+01, 1.0827183386112070e+01, 5.9506008038391904e+00},
      {1.0679214104755907e+01, 1.0256306695339514e+01, 6.0539789067262806e+00},
      {1.0300516001613406e+01, 1.0705871521244774e+01, 6.1100781268686282e+00},
      {7.7547978923146133e+00, 7.3312114720746733e+00, 8.2314114926064885e+00},
      {9.7805236883586026e+00, 8.8271808376570640e+00, 6.8676947909451975e+00},
      {1.2185813161301811e+01, 9.2508853179479154e+00, 9.5079106890142899e+00},
      {1.2362505596275494e+01, 9.0528347413795220e+00, 1.0423573010630729e+01},
      {1.2432847311987068e+01, 9.0999922826941830e+00, 1.0391299758013487e+01},
      {1.0819672098846675e+01, 1.3130334056252668e+01, 5.9673157728033477e+00},
      {1.1212841630363190e+01, 1.2596766126506250e+01, 5.9105200439896963e+00},
      {7.3862708161899420e+00, 1.3927286963269168e+01, 7.7937755723694497e+00},
      {9.1239602611250721e+00, 1.3812025136247616e+01, 6.7536684988630249e+00},
      {7.7687666281637711e+00, 1.3945087163773147e+01, 7.4501698489965502e+00},
      {1.1228570644183304e+01, 1.3243496264706550e+01, 6.6331426910799500e+00},
      {1.1471779057296354e+01, 1.3106790101543401e+01, 6.8078044061936236e+00},
      {1.2617730760816261e+01, 1.1210262458139558e+01, 1.0957046175042439e+01},
      {8.7821609516994847e+00, 7.3592284428109629e+00, 9.8408090288223100e+00},
      {9.4146152477547851e+00, 7.5177044398708261e+00, 1.0386817664137087e+01},
      {5.1050468912163218e+00, 9.2671050652075255e+00, 9.8768874081028777e+00},
      {3.4756860560651344e+00, 1.1060630289957309e+01, 9.6135955499245043e+00},
      {4.2242589427755330e+00, 9.5212731181066932e+00, 9.3000741578865433e+00},
      {4.0294889007033330e+00, 9.8094292727451169e+00, 9.3134013392383892e+00},
      {8.4268023127501266e+00, 1.2124535344541494e+01, 1.1775626800784281e+01},
      {1.0318801341654785e+01, 1.1284501564314324e+01, 1.2540914168618894e+01},
      {6.7618236370851754e+00, 1.0056128851232097e+01, 1.1731483435704792e+01},
      {9.3634086176690481e+00, 9.5815175593385149e+00, 1.2631264272039072e+01},
      {9.3051742753201783e+00, 9.5433062293222868e+00, 1.2622069526540574e+01},
      {3.6935708992946052e+00, 1.2416637603968848e+01, 1.0266670950445153e+01},
      {3.4897726839074101e+00, 1.2122762571358361e+01, 1.0270389467069482e+01},
  };
  const datastructure::CrsMapUncompressed<int32_t> faces = {
      {3, 0, 9, 10, 1, 2},
      {2, 1, 6, 5},
      {12, 14, 9, 0},
      {10, 9, 14, 15},
      {15, 16, 8, 6, 1, 10},
      {17, 4, 5, 6, 8, 7, 18},
      {21, 4, 17, 19},
      {22, 20, 13, 12, 0, 3},
      {3, 2, 5, 4, 21, 22},
      {23, 28, 29, 25, 27, 26, 24},
      {8, 16, 24, 26, 7},
      {11, 28, 23},
      {11, 23, 24, 16, 15, 14, 12, 13},
      {21, 19, 25, 29, 20, 22},
      {19, 17, 18, 27, 25},
      {26, 27, 18, 7},
      {13, 20, 29, 28, 11}};
  geometry::Cell3D<double, int32_t> cell(faces, vtxs);

  geometry::Simplexify<3> triangulation(cell, true);

  // check the subtriangulation of each face is coplanar
  for (Eigen::Index fi = 0; fi < cell.nfaces(); ++fi) {
    const auto trifaces = triangulation.getSubsimplexesListFacet(fi);
    if (trifaces.cols() > 1) {
      std::set<int32_t> pts_ids(
          trifaces.data(), trifaces.data() + trifaces.size());
      Eigen::Matrix3Xd pts(3, pts_ids.size());
      Eigen::Index i = 0;
      for (auto id : pts_ids) {
        pts.col(i++) = triangulation.getPointList().col(id);
      }
      EXPECT_TRUE(internal::arePointsCoplanarSVD(pts));
    }
  }
}

TEST(GeometryTest, TriangulationIntegration) {
  const int32_t n_pts = 6;
  vulpes::geometry::Cell2D<double> cell;
  cell.vtxs().resize(2, n_pts);
  for (int32_t i = 0; i < n_pts; ++i) {
    double t = i / static_cast<double>(n_pts);
    cell.vtxs().coeffRef(0, i) = std::cos(t * 2 * M_PI) + 0.5;
    cell.vtxs().coeffRef(1, i) = std::sin(t * 2 * M_PI) + 0.5;
  }

  geometry::Simplexify<2> triangulation(cell);

  const int32_t max_deg = 6;
  const auto [area_ints, edge_ints] =
      qfree::integrateMonomialsQFree2D<false>(cell, max_deg);

  const auto qsimplx = qrule::QuadratureLibrary<2, double>::getRule(
      qrule::QuadratureElemType::Simplex, max_deg + 1);
  const auto qgauss = qrule::QuadratureLibrary<2, double>::getRule(
      qrule::QuadratureElemType::TensorLegendre, max_deg / 2 + 1);

  for (int32_t i = 0; i < max_deg; ++i) {
    for (int32_t j = 0; j < max_deg; ++j) {
      if (i + j > max_deg) {
        continue;
      }
      // qfree integral
      std::cout << i << " " << j << " | " << area_ints(i, j);
      // tessellation integral
      {
        double integral = 0.0;

        const auto& triangles = triangulation.getSimplexesList();
        const auto& points = triangulation.getPointList();
        for (int32_t k = 0; k < triangulation.getNumSimplexes(); ++k) {
          const Point<double, 2> p1 = points.col(triangles.coeff(0, k));
          Eigen::Matrix2d P;
          P.col(0) = points.col(triangles.coeff(1, k)) - p1;
          P.col(1) = points.col(triangles.coeff(2, k)) - p1;
          const double jac = std::abs(vmath::determinant(P));
          double loc_integral = 0.0;
          for (std::size_t q = 0; q < qsimplx->nodes.size(); ++q) {
            Eigen::Map<const Point<double, 2>> qpt01(
                qsimplx->nodes[q].point.data());
            const Point<double, 2> p = P * qpt01 + p1;
            loc_integral += qsimplx->nodes[q].weight * vmath::ipow(p[0], i) *
                            vmath::ipow(p[1], j);
          }
          integral += loc_integral * jac;
        }
        std::cout << " | " << std::abs(integral + area_ints(i, j));
        EXPECT_NEAR(integral, area_ints(i, j), 1e-15);
      }
      // sukumar integration
      {
        double integral = 0.0;
        const auto n_vtxs = cell.vtxs().cols();
        for (int32_t k = 0; k < n_vtxs; ++k) {
          const double x1 = cell.vtxs()(0, k);
          const double y1 = cell.vtxs()(1, k);
          const double x2 = cell.vtxs()(0, (k + 1) % n_vtxs);
          const double y2 = cell.vtxs()(1, (k + 1) % n_vtxs);

          const double y2y1 = y2 - y1;
          const double x1x2 = x1 - x2;
          const double dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
          const double bi = (y2y1 * x1 + x1x2 * y1) / dij;
          const double A = bi * dij;

          double loc_int = 0.0;
          for (std::size_t q = 0; q < qgauss->nodes.size(); ++q) {
            const double t = qgauss->nodes[q].point[0];
            const double r = qgauss->nodes[q].point[1];
            const double x = r * (x1 * (1 - t) + x2 * t);
            const double y = r * (y1 * (1 - t) + y2 * t);
            loc_int += qgauss->nodes[q].weight * r * vmath::ipow(x, i) *
                       vmath::ipow(y, j);
          }
          integral += A * loc_int;
        }
        EXPECT_NEAR(integral, area_ints(i, j), 1e-15);
        std::cout << " | " << std::abs(integral - area_ints(i, j));
      }
      std::cout << std::endl;
    }
  }
}

TEST(GeometryTest, TriangulationIntegrationSurface) {
  const int32_t n_pts = 6;
  constexpr std::size_t dim = 2;

  vulpes::geometry::Cell2D<double> cell;
  cell.vtxs().resize(2, n_pts);
  for (int32_t i = 0; i < n_pts; ++i) {
    double t = i / static_cast<double>(n_pts);
    cell.vtxs().coeffRef(0, i) = std::sin(t * 2 * M_PI) + 0.5;
    cell.vtxs().coeffRef(1, i) = std::cos(t * 2 * M_PI) + 0.5;
  }

  geometry::Simplexify<dim> triangulation(cell);

  const int32_t max_deg = 6;
  const auto [area_ints, edge_ints] =
      qfree::integrateMonomialsQFree2D<false>(cell, max_deg);
  const auto qrule1d = qrule::QuadratureLibrary<1, double>::getRule(
      qrule::QuadratureElemType::TensorLegendre, max_deg / 2 + 1);

  for (int32_t i = 0; i < max_deg; ++i) {
    for (int32_t j = 0; j < max_deg; ++j) {
      if (i + j > max_deg) {
        continue;
      }
      for (int32_t fi = 0; fi < cell.nfaces(); ++fi) {
        // qfree integral
        std::cout << i << " " << j << " " << fi << " | " << edge_ints(i, j, fi)
                  << " ";
        // tessellation
        double integral = 0.0;
        const auto face_subsimplexes =
            triangulation.getSubsimplexesListFacet(fi);
        const auto nsubsimplexes = face_subsimplexes.cols();
        const auto simplexification_pts = triangulation.getPointList();
        EXPECT_EQ(nsubsimplexes, 1);
        for (int64_t k = 0; k < nsubsimplexes; ++k) {
          // build the transformation from the reference simplex
          const Eigen::Vector<int32_t, dim> subsimplex =
              face_subsimplexes.col(k);
          Eigen::Vector<double, dim> translation =
              simplexification_pts.col(subsimplex[0]);
          Eigen::Matrix<double, dim, dim - 1> jacobian;
          for (std::size_t d = 0; d < dim - 1; ++d) {
            jacobian.col(d) =
                simplexification_pts.col(subsimplex[d + 1]) - translation;
          }
          // map the q nodes to the simplex
          double loc_integral = 0.0;
          for (std::size_t q = 0; q < qrule1d->nodes.size(); ++q) {
            const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
                qrule1d->nodes[q].point.data());
            const Eigen::Vector<double, 2> pt_map_dst =
                jacobian * pt_map_src + translation;
            loc_integral += qrule1d->nodes[q].weight *
                            vmath::ipow(pt_map_dst[0], i) *
                            vmath::ipow(pt_map_dst[1], j);
          }
          integral += loc_integral * jacobian.norm();
        }
        std::cout << integral << " | "
                  << std::abs(integral - edge_ints(i, j, fi));
        std::cout << std::endl;
        EXPECT_NEAR(integral, edge_ints(i, j, fi), 2e-15);
      }
    }
  }
}

TEST(GeometryTest, TetrahedralizeIntegration) {
  using Point = Mesh3D<double, int>::SelfPoint;

  constexpr double PHI1 = .525731112119133606;
  constexpr double PHI2 = .850650808352039932;

  std::vector<Point> ico_vtxs = {
      {-PHI1, 0.0, PHI2}, {PHI1, 0.0, PHI2},   {-PHI1, 0.0, -PHI2},
      {PHI1, 0.0, -PHI2}, {0.0, PHI2, PHI1},   {0.0, PHI2, -PHI1},
      {0.0, -PHI2, PHI1}, {0.0, -PHI2, -PHI1}, {PHI2, PHI1, 0.0},
      {-PHI2, PHI1, 0.0}, {PHI2, -PHI1, 0.0},  {-PHI2, -PHI1, 0.0}};
  for (auto& pt : ico_vtxs) {
    pt.array() += 0.5;
  }

  datastructure::CrsMapUncompressed<int32_t> ico_faces = {
      {0, 1, 4},  {0, 4, 9},  {9, 4, 5},  {4, 8, 5},  {4, 1, 8},
      {8, 1, 10}, {8, 10, 3}, {5, 8, 3},  {5, 3, 2},  {2, 3, 7},
      {7, 3, 10}, {7, 10, 6}, {7, 6, 11}, {11, 6, 0}, {0, 6, 1},
      {6, 10, 1}, {9, 11, 0}, {9, 2, 11}, {9, 5, 2},  {7, 11, 2}};
  geometry::Cell3D<double, int32_t> cell(ico_faces, ico_vtxs);

  Tetrahedralization tetrify(cell);

  const int32_t max_deg = 6;
  const auto [vol_ints, _] =
      qfree::integrateMonomialsQFree3D<true, false>(cell, max_deg);

  const auto qrule_tet = qrule::QuadratureLibrary<3, double>::getRule(
      qrule::QuadratureElemType::Simplex, max_deg + 1);
  const auto qrule_gauss = qrule::QuadratureLibrary<3, double>::getRule(
      qrule::QuadratureElemType::TensorLegendre, max_deg / 2 + 2);

  for (int32_t i = 0; i < max_deg; ++i) {
    for (int32_t j = 0; j < max_deg; ++j) {
      for (int32_t k = 0; k < max_deg; ++k) {
        if (i + j + k > max_deg) {
          continue;
        }
        const double qfree_integral = vol_ints(i, j, k);
        // qfree integral
        std::cout << i << " " << j << " " << k << " | " << qfree_integral;

        // tessellation integral
        {
          double integral = 0.0;
          const auto& tetras = tetrify.getTetrahedronList();
          const auto& points = tetrify.getPointList();
          for (int32_t l = 0; l < tetrify.getNumTetrahedra(); ++l) {
            const Point p1 = points.col(tetras(0, l));
            Eigen::Matrix3d P;
            P.col(0) = points.col(tetras(1, l)) - p1;
            P.col(1) = points.col(tetras(2, l)) - p1;
            P.col(2) = points.col(tetras(3, l)) - p1;
            const double jac = std::abs(vmath::determinant(P));
            double loc_integral = 0.0;
            for (std::size_t q = 0; q < qrule_tet->nodes.size(); ++q) {
              Eigen::Map<const Point> qpt01(qrule_tet->nodes[q].point.data());
              const Point p = P * qpt01 + p1;
              loc_integral += qrule_tet->nodes[q].weight * vmath::pow(p[0], i) *
                              vmath::pow(p[1], j) * vmath::pow(p[2], k);
            }
            integral += loc_integral * jac;
          }
          std::cout << " | " << std::abs(integral + qfree_integral);
          EXPECT_NEAR(integral, qfree_integral, 1e-14);
        }

        // sukumar integration
        {
          double integral = 0.0;
          for (int64_t face_id = 0; face_id < cell.nfaces(); ++face_id) {
            const auto face = cell.faces()[face_id];
            const auto x0i = cell.vtxs().col(face[0]);
            for (int32_t l = 0; l < face.size(); ++l) {
              const Point v1 = cell.vtxs().col(face[l]);
              const Point v2 = cell.vtxs().col(face[(l + 1) % face.size()]);
              const auto Vij6 = x0i.dot((v1 - x0i).cross(v2 - v1));

              double loc_int = 0.0;
              for (std::size_t q = 0; q < qrule_gauss->nodes.size(); ++q) {
                const double t = qrule_gauss->nodes[q].point[0];
                const double r = qrule_gauss->nodes[q].point[1];
                const double u = qrule_gauss->nodes[q].point[2];

                const Point xyz = r * (t * (v1 * (1 - u) + v2 * u - x0i) + x0i);

                const double f_phi = vmath::pow(xyz[0], i) *
                                     vmath::pow(xyz[1], j) *
                                     vmath::pow(xyz[2], k);
                loc_int += (f_phi * r * r * t * qrule_gauss->nodes[q].weight);
              }
              integral += loc_int * Vij6;
            }
          }
          std::cout << " | " << std::abs(integral - qfree_integral)
                    << std::endl;
          EXPECT_NEAR(integral, qfree_integral, 1e-14);
        }
      }
    }
  }
}

TEST(GeometryTest, TetrahedralizeIntegrationSurface) {
  using Point = Mesh3D<double, int>::SelfPoint;
  constexpr std::size_t dim = 3;

  const std::vector<Point> vtxs = {
      {1.0556786197845264e+01, 1.3210727116318314e+01, 6.0112767316069791e+00},
      {1.1202742825280332e+01, 1.0827183386112070e+01, 5.9506008038391904e+00},
      {1.0679214104755907e+01, 1.0256306695339514e+01, 6.0539789067262806e+00},
      {1.0300516001613406e+01, 1.0705871521244774e+01, 6.1100781268686282e+00},
      {7.7547978923146133e+00, 7.3312114720746733e+00, 8.2314114926064885e+00},
      {9.7805236883586026e+00, 8.8271808376570640e+00, 6.8676947909451975e+00},
      {1.2185813161301811e+01, 9.2508853179479154e+00, 9.5079106890142899e+00},
      {1.2362505596275494e+01, 9.0528347413795220e+00, 1.0423573010630729e+01},
      {1.2432847311987068e+01, 9.0999922826941830e+00, 1.0391299758013487e+01},
      {1.0819672098846675e+01, 1.3130334056252668e+01, 5.9673157728033477e+00},
      {1.1212841630363190e+01, 1.2596766126506250e+01, 5.9105200439896963e+00},
      {7.3862708161899420e+00, 1.3927286963269168e+01, 7.7937755723694497e+00},
      {9.1239602611250721e+00, 1.3812025136247616e+01, 6.7536684988630249e+00},
      {7.7687666281637711e+00, 1.3945087163773147e+01, 7.4501698489965502e+00},
      {1.1228570644183304e+01, 1.3243496264706550e+01, 6.6331426910799500e+00},
      {1.1471779057296354e+01, 1.3106790101543401e+01, 6.8078044061936236e+00},
      {1.2617730760816261e+01, 1.1210262458139558e+01, 1.0957046175042439e+01},
      {8.7821609516994847e+00, 7.3592284428109629e+00, 9.8408090288223100e+00},
      {9.4146152477547851e+00, 7.5177044398708261e+00, 1.0386817664137087e+01},
      {5.1050468912163218e+00, 9.2671050652075255e+00, 9.8768874081028777e+00},
      {3.4756860560651344e+00, 1.1060630289957309e+01, 9.6135955499245043e+00},
      {4.2242589427755330e+00, 9.5212731181066932e+00, 9.3000741578865433e+00},
      {4.0294889007033330e+00, 9.8094292727451169e+00, 9.3134013392383892e+00},
      {8.4268023127501266e+00, 1.2124535344541494e+01, 1.1775626800784281e+01},
      {1.0318801341654785e+01, 1.1284501564314324e+01, 1.2540914168618894e+01},
      {6.7618236370851754e+00, 1.0056128851232097e+01, 1.1731483435704792e+01},
      {9.3634086176690481e+00, 9.5815175593385149e+00, 1.2631264272039072e+01},
      {9.3051742753201783e+00, 9.5433062293222868e+00, 1.2622069526540574e+01},
      {3.6935708992946052e+00, 1.2416637603968848e+01, 1.0266670950445153e+01},
      {3.4897726839074101e+00, 1.2122762571358361e+01, 1.0270389467069482e+01},
  };
  const datastructure::CrsMapUncompressed<int32_t> faces = {
      {3, 0, 9, 10, 1, 2},
      {2, 1, 6, 5},
      {12, 14, 9, 0},
      {10, 9, 14, 15},
      {15, 16, 8, 6, 1, 10},
      {17, 4, 5, 6, 8, 7, 18},
      {21, 4, 17, 19},
      {22, 20, 13, 12, 0, 3},
      {3, 2, 5, 4, 21, 22},
      {23, 28, 29, 25, 27, 26, 24},
      {8, 16, 24, 26, 7},
      {11, 28, 23},
      {11, 23, 24, 16, 15, 14, 12, 13},
      {21, 19, 25, 29, 20, 22},
      {19, 17, 18, 27, 25},
      {26, 27, 18, 7},
      {13, 20, 29, 28, 11}};
  geometry::Cell3D<double, int32_t> cell(faces, vtxs);

  geometry::Simplexify<3> triangulation(cell, true);

  const int32_t max_deg = 6;
  const auto [vol_ints, face_ints] =
      qfree::integrateMonomialsQFree3D<true, false>(cell, max_deg);

  const auto qrule2d = qrule::QuadratureLibrary<2, double>::getRule(
      qrule::QuadratureElemType::Simplex, max_deg + 1);

  for (int32_t i = 0; i < max_deg; ++i) {
    for (int32_t j = 0; j < max_deg; ++j) {
      for (int32_t k = 0; k < max_deg; ++k) {
        if (i + j + k > max_deg) {
          continue;
        }
        for (int32_t fi = 0; fi < cell.nfaces(); ++fi) {
          const double qfree_integral = face_ints(i, j, k, fi);
          // tessellation integral
          double integral = 0.0;
          const auto face_subsimplexes =
              triangulation.getSubsimplexesListFacet(fi);
          const auto nsubsimplexes = face_subsimplexes.cols();
          const auto simplexification_pts = triangulation.getPointList();
          for (int64_t ti = 0; ti < nsubsimplexes; ++ti) {
            // build the transformation from the reference simplex
            const Eigen::Vector<int32_t, dim> subsimplex =
                face_subsimplexes.col(ti);
            Eigen::Vector<double, dim> translation =
                simplexification_pts.col(subsimplex[0]);
            Eigen::Matrix<double, dim, dim - 1> jacobian;
            for (std::size_t d = 0; d < dim - 1; ++d) {
              jacobian.col(d) =
                  simplexification_pts.col(subsimplex[d + 1]) - translation;
            }
            // map the q nodes to the simplex
            double loc_integral = 0.0;
            for (std::size_t q = 0; q < qrule2d->nodes.size(); ++q) {
              const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
                  qrule2d->nodes[q].point.data());
              const Eigen::Vector<double, dim> pt_map_dst =
                  jacobian * pt_map_src + translation;
              const double eval = vmath::pow(pt_map_dst[0], i) *
                                  vmath::pow(pt_map_dst[1], j) *
                                  vmath::pow(pt_map_dst[2], k);
              loc_integral += qrule2d->nodes[q].weight * eval;
            }
            const double area = jacobian.col(0).cross(jacobian.col(1)).norm();
            integral += loc_integral * area;
          }
          std::cout << i << " " << j << " " << k << " " << fi << " | "
                    << qfree_integral << " " << integral << " | "
                    << std::abs(integral - qfree_integral) << std::endl;
          const auto toll = std::min(1e-6, 1e-14 * std::abs(qfree_integral));
          EXPECT_NEAR(integral, qfree_integral, toll);
        }
      }
    }
  }
}

}  // namespace geometry
}  // namespace vulpes
