// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#include <chrono>
#include <cmath>
#include <iostream>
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

  // check that the surface is made by segments with the original vertexes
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

TEST(GeometryTest, TetrahedralizeSurface) {
  using Point = Mesh3D<double, int>::SelfPoint;
  const std::vector<Point> vtxs = {
      {0.55, 3.21, -3.98},   {1.20, 0.82, -4.04},   {0.67, 0.25, -3.94},
      {0.30, 0.70, -3.88},   {-2.24, -2.66, -1.76}, {-0.21, -1.17, -3.13},
      {2.18, -0.74, -0.49},  {2.36, -0.94, 0.42},   {2.43, -0.90, 0.39},
      {0.81, 3.13, -4.03},   {1.21, 2.59, -4.08},   {-2.61, 3.92, -2.20},
      {-0.87, 3.81, -3.24},  {-2.23, 3.94, -2.54},  {1.22, 3.24, -3.36},
      {1.47, 3.10, -3.19},   {2.61, 1.21, 0.95},    {-1.21, -2.64, -0.15},
      {-0.58, -2.48, 0.38},  {-4.89, -0.73, -0.12}, {-6.52, 1.06, -0.38},
      {-5.77, -0.47, -0.69}, {-5.97, -0.19, -0.68}, {-1.57, 2.12, 1.77},
      {0.31, 1.28, 2.54},    {-3.23, 0.05, 1.73},   {-0.63, -0.41, 2.63},
      {-0.69, -0.45, 2.62},  {-6.30, 2.41, 0.26},   {-6.51, 2.12, 0.27},
  };
  const datastructure::CrsMapUncompressed<int32_t> faces = {
      {2, 1, 10, 9, 0, 3},
      {5, 6, 1, 2},
      {0, 9, 14, 12},
      {15, 14, 9, 10},
      {10, 1, 6, 8, 16, 15},
      {18, 7, 8, 6, 5, 4, 17},
      {19, 17, 4, 21},
      {3, 0, 12, 13, 20, 22},
      {22, 21, 4, 5, 2, 3},
      {24, 26, 27, 25, 29, 28, 23},
      {7, 26, 24, 16, 8},
      {23, 28, 11},
      {13, 12, 14, 15, 16, 24, 23, 11},
      {22, 20, 29, 25, 19, 21},
      {25, 27, 18, 17, 19},
      {7, 18, 27, 26},
      {11, 28, 29, 20, 13},
  };
  geometry::Cell3D<double, int32_t> cell(faces, vtxs);

  geometry::Simplexify<3> triangulation(cell, true);

  // check the subtriangulation of each face is coplanar
  for (Eigen::Index fi = 0; fi < cell.nfaces(); ++fi) {
    // TODO
    std::cout << triangulation.getSubsimplexesListFacet(fi) << std::endl;
  }
}

TEST(GeometryTest, TriangulationIntegration) {
  const int n_pts = 6;
  vulpes::geometry::Cell2D<double> cell;
  cell.vtxs().resize(2, n_pts);
  for (int i = 0; i < n_pts; ++i) {
    double t = i / static_cast<double>(n_pts);
    cell.vtxs().coeffRef(0, i) = std::sin(t * 2 * M_PI) + 0.5;
    cell.vtxs().coeffRef(1, i) = std::cos(t * 2 * M_PI) + 0.5;
  }

  geometry::Simplexify<2> triangulation(cell);

  std::cout << "Generated points:\n";
  for (int i = 0; i < triangulation.getNumPoints(); i++) {
    std::cout << "Pt " << i << ": "
              << triangulation.getPointList().col(i).transpose() << std::endl;
  }
  std::cout << "Generated triangles:\n";
  for (int i = 0; i < triangulation.getNumSimplexes(); i++) {
    std::cout << "Triangle " << i << ": "
              << triangulation.getSimplexesList().col(i).transpose()
              << std::endl;
  }

  // //////////////////////////////////////////////////////////////////////

  std::cout << cell.vtxs() << std::endl;

  int max_deg = 6;
  const auto [area_ints, edge_ints] =
      qfree::integrateMonomialsQFree2D<false>(cell, max_deg);

  for (int i = 0; i < max_deg; ++i) {
    for (int j = 0; j < max_deg; ++j) {
      if (i + j > max_deg) {
        continue;
      }
      // qfree integral
      std::cout << i << " " << j << " | " << area_ints(i, j);
      // tesselation integral
      {
        const auto qrule = qrule::QuadratureLibrary<2, double>::getRule(
            qrule::QuadratureElemType::Simplex, max_deg + 1);
        double integral = 0.0;

        const auto& triangles = triangulation.getSimplexesList();
        const auto& points = triangulation.getPointList();
        for (int k = 0; k < triangulation.getNumSimplexes(); ++k) {
          const Point<double, 2> p1 = points.col(triangles.coeff(0, k));
          Eigen::Matrix2d P;
          P.col(0) = points.col(triangles.coeff(1, k)) - p1;
          P.col(1) = points.col(triangles.coeff(2, k)) - p1;
          const double jac = std::abs(vmath::determinant(P));
          double loc_integral = 0.0;
          for (std::size_t q = 0; q < qrule->nodes.size(); ++q) {
            Eigen::Map<const Point<double, 2>> qpt01(
                qrule->nodes[q].point.data());
            const Point<double, 2> p = P * qpt01 + p1;
            loc_integral += qrule->nodes[q].weight * vmath::ipow(p[0], i) *
                            vmath::ipow(p[1], j);
          }
          integral += loc_integral * jac;
        }
        std::cout << " | " << std::abs(integral + area_ints(i, j));
        EXPECT_NEAR(-integral, area_ints(i, j), 1e-15);
      }
      // sukumar integration
      {
        const auto qrule = qrule::QuadratureLibrary<2, double>::getRule(
            qrule::QuadratureElemType::TensorLegendre, max_deg / 2 + 1);
        double integral = 0.0;
        const auto n_vtxs = cell.vtxs().cols();
        for (int k = 0; k < n_vtxs; ++k) {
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
          for (std::size_t q = 0; q < qrule->nodes.size(); ++q) {
            const double t = qrule->nodes[q].point[0];
            const double r = qrule->nodes[q].point[1];
            const double x = r * (x1 * (1 - t) + x2 * t);
            const double y = r * (y1 * (1 - t) + y2 * t);
            loc_int += qrule->nodes[q].weight * r * vmath::ipow(x, i) *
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
      {0, 4, 1},  {0, 9, 4},  {9, 5, 4},  {4, 5, 8},  {4, 8, 1},
      {8, 10, 1}, {8, 3, 10}, {5, 3, 8},  {5, 2, 3},  {2, 7, 3},
      {7, 10, 3}, {7, 6, 10}, {7, 11, 6}, {11, 0, 6}, {0, 1, 6},
      {6, 1, 10}, {9, 0, 11}, {9, 11, 2}, {9, 2, 5},  {7, 2, 11}};
  geometry::Cell3D<double, int32_t> cell(ico_faces, ico_vtxs);

  Tetrahedralization tetrify(cell);

  for (const auto& face : ico_faces) {
    const auto& p1 = ico_vtxs[face[0]];
    const auto& p2 = ico_vtxs[face[1]];
    const auto& p3 = ico_vtxs[face[2]];

    Eigen::Vector3d x0 = (p1 + p2 + p3) / 3;
    x0.normalize();
    const Eigen::Vector3d v1 = p2 - p1;
    const Eigen::Vector3d v2 = p3 - p1;
    Eigen::Vector3d normal = v1.cross(v2);
    normal.normalize();
    std::cout << std::scientific << std::setprecision(4);
    // check that the orientation of vertexes on face is consistent
    std::cout << "The normal vector to the plane is: " << normal.transpose()
              << " | " << (normal + x0).norm() << std::endl;
  }

  // /////////////////////////////////////////////////////////////////////////////

  int32_t max_deg = 8;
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

        // tesselation integral
        {
          double integral = 0.0;
          const auto& tetras = tetrify.getTetrahedronList();
          const auto& points = tetrify.getPointList();
          for (int l = 0; l < tetrify.getNumTetrahedra(); ++l) {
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
          EXPECT_NEAR(-integral, qfree_integral, 1e-14);
        }

        // sukumar integration
        {
          double integral = 0.0;
          for (int64_t face_id = 0; face_id < cell.nfaces(); ++face_id) {
            const auto face = cell.faces()[face_id];
            const auto x0i = cell.vtxs().col(face[0]);
            for (int l = 0; l < face.size(); ++l) {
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

}  // namespace geometry
}  // namespace vulpes
