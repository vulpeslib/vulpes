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
#include <tetgen.h>
#include <triangle.h>

#include <chrono>
#include <cmath>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace geometry {

TEST(GeometryTest, Triangulation) {
  using namespace triangle;
  struct triangulateio in, out;

  /* Define input points. */

  in.numberofpoints = 6;
  in.numberofpointattributes = 0;

  vulpes::geometry::Cell2D<double> cell;
  cell.vtxs.resize(2, in.numberofpoints);

  in.pointlist = cell.vtxs.data();
  for (int i = 0; i < in.numberofpoints; ++i) {
    double t = i / double(in.numberofpoints);
    cell.vtxs.coeffRef(0, i) = std::sin(t * 2 * M_PI) + 0.5;
    cell.vtxs.coeffRef(1, i) = std::cos(t * 2 * M_PI) + 0.5;
  }
  in.pointattributelist = NULL;
  in.pointmarkerlist = NULL;
  in.segmentmarkerlist = NULL;

  in.numberofsegments = in.numberofpoints;
  std::vector<int> segmentlist = {0};
  for (int i = 1; i < in.numberofpoints; ++i) {
    segmentlist.push_back(i);
    segmentlist.push_back(i);
  }
  segmentlist.push_back(0);

  in.segmentlist = segmentlist.data();

  in.numberofholes = 0;
  in.numberofregions = 0;
  in.regionlist = NULL;

  /* Make necessary initializations so that Triangle can return a */
  /*   triangulation in `mid' and a voronoi diagram in `vorout'.  */

  out.pointlist = (REAL *)NULL; /* Not needed if -N switch used. */
  /* Not needed if -N switch used or number of point attributes is zero: */
  out.pointattributelist = (REAL *)NULL;
  out.pointmarkerlist = (int *)NULL; /* Not needed if -N or -B switch used. */
  out.trianglelist = (int *)NULL;    /* Not needed if -E switch used. */
  /* Not needed if -E switch used or number of triangle attributes is zero: */
  out.triangleattributelist = (REAL *)NULL;
  out.neighborlist = (int *)NULL; /* Needed only if -n switch used. */
  /* Needed only if segments are output (-p or -c) and -P not used: */
  out.segmentlist = (int *)NULL;
  /* Needed only if segments are output (-p or -c) and -P and -B not used: */
  out.segmentmarkerlist = (int *)NULL;
  out.edgelist = (int *)NULL;       /* Needed only if -e switch used. */
  out.edgemarkerlist = (int *)NULL; /* Needed if -e used and -B not used. */

  /* Triangulate the points.  Switches are chosen to read and write a  */
  /*   PSLG (p), preserve the convex hull (c), number everything from  */
  /*   zero (z), assign a regional attribute to each element (A), and  */
  /*   produce an edge list (e), a Voronoi diagram (v), and a triangle */
  /*   neighbor list (n).                                              */

  // TODO: is we skip `parsecommandline` and pass directly the options we could
  // reduce the cost of about 10%
  const char *options[] = {"pzeqQ"};
  struct behavior b;
  parsecommandline(1, options, &b);
  triangulate(b, &in, &out, NULL);

  std::cout << "Generated points:\n";
  for (int i = 0; i < out.numberofpoints; i++) {
    std::cout << "Pt " << i << ": (" << out.pointlist[i * 2] << ", "
              << out.pointlist[i * 2 + 1] << ")\n";
  }
  std::cout << "Generated triangles:\n";
  for (int i = 0; i < out.numberoftriangles; i++) {
    std::cout << "Triangle " << i << ": (" << out.trianglelist[i * 3] << ", "
              << out.trianglelist[i * 3 + 1] << ", "
              << out.trianglelist[i * 3 + 2] << ")\n";
  }
  // TODO: free memory

  //////////////////////////////////////////////////////////////////////

  std::cout << cell.vtxs << std::endl;

  int max_deg = 6;
  const auto [area_ints, edge_ints] =
      qfree::quadratureFree2D<false>(cell, max_deg);

  for (int i = 0; i < max_deg; ++i) {
    for (int j = 0; j < max_deg; ++j) {
      if (i + j > max_deg) {
        continue;
      }
      // qfree integral
      std::cout << i << " " << j << " | " << area_ints(i, j);
      // tesselation integral
      {
        const auto qrule = vulpes::qrule::castRule<double>(
            vulpes::qrule::getTriangleTabledQuadrature(max_deg + 1));

        double integral = 0.0;

        for (int k = 0; k < out.numberoftriangles; ++k) {
          const auto id1 = out.trianglelist[k * 3];
          const auto id2 = out.trianglelist[k * 3 + 1];
          const auto id3 = out.trianglelist[k * 3 + 2];
          const double x1 = out.pointlist[id1 * 2 + 0];
          const double y1 = out.pointlist[id1 * 2 + 1];
          const double x2 = out.pointlist[id2 * 2 + 0];
          const double y2 = out.pointlist[id2 * 2 + 1];
          const double x3 = out.pointlist[id3 * 2 + 0];
          const double y3 = out.pointlist[id3 * 2 + 1];
          const double jac =
              std::abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) / 4;
          for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
            const double x_ref = (qrule.nodes[q].point[0] + 1.0) / 2;
            const double y_ref = (qrule.nodes[q].point[1] + 1.0) / 2;
            const double x = x1 + x_ref * (x2 - x1) + y_ref * (x3 - x1);
            const double y = y1 + x_ref * (y2 - y1) + y_ref * (y3 - y1);

            integral += qrule.nodes[q].weight * vmath::ipow(x, i) *
                        vmath::ipow(y, j) * jac;
          }
        }
        std::cout << " | " << std::abs(integral + area_ints(i, j));
      }
      // sukumar integration
      {
        const auto qrule_mpf =
            vulpes::qrule::gmpGaussLegendreQuadrature(max_deg / 2 + 1, 512);
        const auto qrule_tensor_mpf =
            vulpes::qrule::buildTensorQuadrature<2>(qrule_mpf);
        const auto qrule = vulpes::qrule::castRule<double>(qrule_tensor_mpf);
        double integral = 0.0;
        for (int k = 0; k < in.numberofsegments; ++k) {
          const double x1 = cell.vtxs(0, (k + 0) % in.numberofsegments);
          const double y1 = cell.vtxs(1, (k + 0) % in.numberofsegments);
          const double x2 = cell.vtxs(0, (k + 1) % in.numberofsegments);
          const double y2 = cell.vtxs(1, (k + 1) % in.numberofsegments);

          const double y2y1 = y2 - y1;
          const double x1x2 = x1 - x2;
          const double dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
          const double bi = (y2y1 * x1 + x1x2 * y1) / dij;
          const double A = bi * dij / 2.0;

          double loc_int = 0.0;
          for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
            const double t = (qrule.nodes[q].point[0] + 1.0) / 2;
            const double r = (qrule.nodes[q].point[1] + 1.0) / 2;
            const double x = r * (x1 * (1 - t) + x2 * t);
            const double y = r * (y1 * (1 - t) + y2 * t);
            loc_int += qrule.nodes[q].weight * r * vmath::ipow(x, i) *
                       vmath::ipow(y, j);
          }
          integral += A * loc_int;
        }
        integral = integral / 2.0;  // * 2.0 (area) / 4.0 (jacobian q rule)
        std::cout << " | " << std::abs(integral - area_ints(i, j));
      }
      std::cout << std::endl;
    }
  }
}

TEST(GeometryTest, V2Triangulation) {
  int n_pts = 6;
  vulpes::geometry::Cell2D<double> cell;
  cell.vtxs.resize(2, n_pts);
  for (int i = 0; i < n_pts; ++i) {
    double t = i / double(n_pts);
    cell.vtxs.coeffRef(0, i) = std::sin(t * 2 * M_PI) + 0.5;
    cell.vtxs.coeffRef(1, i) = std::cos(t * 2 * M_PI) + 0.5;
  }

  geometry::Triangulation triangulation(cell);

  std::cout << "Generated points:\n";
  for (int i = 0; i < triangulation.getNumPoints(); i++) {
    std::cout << "Pt " << i << ": "
              << triangulation.getPointList().col(i).transpose() << std::endl;
  }
  std::cout << "Generated triangles:\n";
  for (int i = 0; i < triangulation.getNumTriangles(); i++) {
    std::cout << "Triangle " << i << ": "
              << triangulation.getTriangleList().col(i).transpose()
              << std::endl;
  }

  // //////////////////////////////////////////////////////////////////////

  std::cout << cell.vtxs << std::endl;

  int max_deg = 6;
  const auto [area_ints, edge_ints] =
      qfree::quadratureFree2D<false>(cell, max_deg);

  for (int i = 0; i < max_deg; ++i) {
    for (int j = 0; j < max_deg; ++j) {
      if (i + j > max_deg) {
        continue;
      }
      // qfree integral
      std::cout << i << " " << j << " | " << area_ints(i, j);
      // tesselation integral
      {
        const auto qrule =
            vulpes::qrule::castRule<double>(vulpes::qrule::getTriangleTabledQuadrature(max_deg + 1));

        double integral = 0.0;

        const auto &triangles = triangulation.getTriangleList();
        const auto &points = triangulation.getPointList();
        for (int k = 0; k < triangulation.getNumTriangles(); ++k) {
          const Point<double, 2> p1 = points.col(triangles.coeff(0, k));
          const Point<double, 2> p2 = points.col(triangles.coeff(1, k));
          const Point<double, 2> p3 = points.col(triangles.coeff(2, k));
          const double jac = std::abs((p2[0] - p1[0]) * (p3[1] - p1[1]) -
                                      (p3[0] - p1[0]) * (p2[1] - p1[1])) /
                             4.0;
          for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
            const double x_ref = qrule.nodes[q].point[0] / 2.0 + 0.5;
            const double y_ref = qrule.nodes[q].point[1] / 2.0 + 0.5;
            const Point<double, 2> p =
                p1 + x_ref * (p2 - p1) + y_ref * (p3 - p1);
            integral += qrule.nodes[q].weight * vmath::ipow(p[0], i) *
                        vmath::ipow(p[1], j) * jac;
          }
        }
        std::cout << " | " << std::abs(integral + area_ints(i, j));
      }
      // sukumar integration
      {
        const auto qrule_mpf =
            vulpes::qrule::gmpGaussLegendreQuadrature(max_deg / 2 + 1, 512);
        const auto qrule_tensor_mpf =
            vulpes::qrule::buildTensorQuadrature<2>(qrule_mpf);
        const auto qrule = vulpes::qrule::castRule<double>(qrule_tensor_mpf);
        double integral = 0.0;
        const auto n_vtxs = cell.vtxs.cols();
        for (int k = 0; k < n_vtxs; ++k) {
          const double x1 = cell.vtxs(0, k);
          const double y1 = cell.vtxs(1, k);
          const double x2 = cell.vtxs(0, (k + 1) % n_vtxs);
          const double y2 = cell.vtxs(1, (k + 1) % n_vtxs);

          const double y2y1 = y2 - y1;
          const double x1x2 = x1 - x2;
          const double dij = std::sqrt(y2y1 * y2y1 + x1x2 * x1x2);
          const double bi = (y2y1 * x1 + x1x2 * y1) / dij;
          const double A = bi * dij;

          double loc_int = 0.0;
          for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
            const double t = (qrule.nodes[q].point[0] + 1.0) / 2;
            const double r = (qrule.nodes[q].point[1] + 1.0) / 2;
            const double x = r * (x1 * (1 - t) + x2 * t);
            const double y = r * (y1 * (1 - t) + y2 * t);
            loc_int += qrule.nodes[q].weight * r * vmath::ipow(x, i) *
                       vmath::ipow(y, j);
          }
          integral += A * loc_int;
        }
        integral = integral / 4.0;  // jacobian q rule
        std::cout << " | " << std::abs(integral - area_ints(i, j));
      }
      std::cout << std::endl;
    }
  }
}

// TEST(GeometryTest, Tetrahedralize) {
//   using Point = Mesh3D<double, int>::SelfPoint;
//   using Cell2Vtx = Mesh3D<double, int>::CellToVtxMapUncompressed;
//   using CellFaceVtx = Mesh3D<double, int>::CellsFaceVtxsUncompressed;

//   constexpr double PHI1 = .525731112119133606;
//   constexpr double PHI2 = .850650808352039932;

//   std::vector<Point> ico_vtxs = {
//       {-PHI1, 0.0, PHI2}, {PHI1, 0.0, PHI2},   {-PHI1, 0.0, -PHI2},
//       {PHI1, 0.0, -PHI2}, {0.0, PHI2, PHI1},   {0.0, PHI2, -PHI1},
//       {0.0, -PHI2, PHI1}, {0.0, -PHI2, -PHI1}, {PHI2, PHI1, 0.0},
//       {-PHI2, PHI1, 0.0}, {PHI2, -PHI1, 0.0},  {-PHI2, -PHI1, 0.0}};

//   Cell2Vtx ico_cell2vtx;
//   ico_cell2vtx.push_back({0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11});
//   CellFaceVtx ico_cell_face_vtx;

//   std::vector<std::vector<int32_t>> tmp = {
//       {0, 4, 1},  {0, 9, 4},  {9, 5, 4},  {4, 5, 8},  {4, 8, 1},
//       {8, 10, 1}, {8, 3, 10}, {5, 3, 8},  {5, 2, 3},  {2, 7, 3},
//       {7, 10, 3}, {7, 6, 10}, {7, 11, 6}, {11, 0, 6}, {0, 1, 6},
//       {6, 1, 10}, {9, 0, 11}, {9, 11, 2}, {9, 2, 5},  {7, 2, 11}};

//   std::vector<std::vector<uint32_t>> utmp = {
//       {0, 4, 1},  {0, 9, 4},  {9, 5, 4},  {4, 5, 8},  {4, 8, 1},
//       {8, 10, 1}, {8, 3, 10}, {5, 3, 8},  {5, 2, 3},  {2, 7, 3},
//       {7, 10, 3}, {7, 6, 10}, {7, 11, 6}, {11, 0, 6}, {0, 1, 6},
//       {6, 1, 10}, {9, 0, 11}, {9, 11, 2}, {9, 2, 5},  {7, 2, 11}};

//   ico_cell_face_vtx.push_back({});
//   auto &row = ico_cell_face_vtx.back();
//   for (const auto &face : tmp) {
//     row.push_back(face.size());
//     for (const auto &e : face) row.push_back(e);
//   }

//   Mesh3D<double, int> ico_mesh(ico_vtxs, ico_cell2vtx, ico_cell_face_vtx);
//   ico_mesh.outputVTU("ico.vtu");

//   ////////////////////////////////////////////////////////////////////////

//   using namespace tetgen;
//   tetgenio in(false);
//   tetgenio out;
//   tetgenio::facet *f;
//   tetgenio::polygon *p;

//   in.firstnumber = 0;

//   in.numberofpoints = ico_vtxs.size();
//   in.pointlist = ico_vtxs[0].data();

//   in.numberoffacets = tmp.size();

//   std::vector<tetgenio::facet> facetlist(in.numberoffacets);
//   std::vector<tetgenio::polygon> polygons(in.numberoffacets);
//   in.facetlist = facetlist.data();
//   in.facetmarkerlist = NULL;

//   for (int i = 0; i < in.numberoffacets; ++i) {
//     f = &in.facetlist[i];
//     f->numberofpolygons = 1;
//     f->polygonlist = &polygons[i];
//     f->numberofholes = 0;
//     f->holelist = NULL;
//     p = &f->polygonlist[0];
//     p->numberofvertices = tmp[i].size();
//     p->vertexlist = tmp[i].data();
//   }

//   // Tetrahedralize the PLC. Switches are chosen to read a PLC (p),
//   //   do quality mesh generation (q) with a specified quality bound
//   //   (1.414), and apply a maximum volume constraint (a0.1).

//   // The -q switch adds new points to improve the mesh quality. It can be
//   used
//   // together with -p (to refine a constrained tetrahedralization), or -r (to
//   // refine a previously generated mesh), -a, or -m (to conform to a mesh
//   sizing
//   // function). TetGen uses two quality constraints on tetrahedra: a maximum
//   // radius- edge ratio bound and a minimum dihedral angle bound. By default,
//   // these two parameters are 2.0 and 0 degrees, respectively. These quality
//   // parameters may be specified after the -q. The two constraints are
//   separated
//   // by a slash ‘/’ (or ‘,’): • the first parameters is the maximum allowable
//   // radius-edge ratio, default is 2.0; and • the second parameters is the
//   // minimum allowable dihedral angle, default is 0 (degree);

//   // 4.2.6 Mesh optimization (-O)
//   // The -O switch specifies the following parameters to control the mesh
//   // optimi- sation procedure of TetGen. All parameters are integers and are
//   // separated by a slash ‘/’. • maximum flip level, • local mesh operations,
//   // and • maximum iterations The maximum flip level is an integer ranged
//   from 0
//   // to 10. If this level is 0, only the elementary (2-3, 3-2, 4-4) flips are
//   // used. Otherwise, TetGen will propagate the flips to adjacent faces to
//   // search an improved configuration. The larger the flip level is, the more
//   // search will be performed, and TetGen may run very slow. The default mesh
//   // optimization flip level is 3. There are three local mesh operations
//   // available in TetGen, which are: • Edge/face flips. • Vertex smoothing. •
//   // Vertex insertion/Deletion. The integer for choosing operations is ranged
//   // from 0 to 7. Here 0 means no operation is chosen (hence no mesh
//   // optimization will be done). Each operation is enabled/disabled by
//   setting
//   // the corresponding bit in this integer. • The 1st bit (the least
//   significant
//   // bit) enables/disables edge/face flips. • The 2nd bit enables/disables
//   // vertex smoothing. • The 3rd bit enables/disables vertex
//   insertion/deletion.
//   // The default is 7, i.e., all of these three operations are enabled.
//   // The last parameter specifies the maximum number of iterations to per-
//   // form the above local mesh operations. The default value is 3

//   tetgenbehavior options;
//   options.plc = 1;                 // -p
//   options.zeroindex = 1;           // -z
//   options.quality = 1;             // -q
//   options.minratio = 2.0;          // -q#, 0.0.
//   options.mindihedral = 3.5;       // -q/#, 5.0.
//   options.opt_max_flip_level = 3;  // -O#, 3.
//   options.opt_scheme = 7;          // -O/#, 7.
//   options.opt_iterations = 3;      // -O//#, 3.
//   tetrahedralize(&options, &in, &out);

//   std::vector<Point> points;

//   std::cout << "# points:" << out.numberofpoints << std::endl;
//   for (int i = 0; i < out.numberofpoints; ++i) {
//     std::cout << out.pointlist[3 * i + 0] << ", ";
//     std::cout << out.pointlist[3 * i + 1] << ", ";
//     std::cout << out.pointlist[3 * i + 2] << std::endl;

//     points.push_back({out.pointlist[3 * i + 0], out.pointlist[3 * i + 1],
//                       out.pointlist[3 * i + 2]});
//   }

//   Cell2Vtx cell2vtx;
//   CellFaceVtx cell_face_vtx;
//   std::cout << "# tetrahedra:" << out.numberoftetrahedra << std::endl;
//   for (int i = 0; i < out.numberoftetrahedra; ++i) {
//     std::cout << out.tetrahedronlist[4 * i + 0] << ", ";
//     std::cout << out.tetrahedronlist[4 * i + 1] << ", ";
//     std::cout << out.tetrahedronlist[4 * i + 2] << ", ";
//     std::cout << out.tetrahedronlist[4 * i + 3] << std::endl;

//     const auto v0 = out.tetrahedronlist[4 * i + 0];
//     const auto v1 = out.tetrahedronlist[4 * i + 1];
//     const auto v2 = out.tetrahedronlist[4 * i + 2];
//     const auto v3 = out.tetrahedronlist[4 * i + 3];

//     cell2vtx.push_back({v0, v1, v2, v3});
//     cell_face_vtx.push_back(
//         {3, v0, v1, v2, 3, v0, v2, v3, 3, v0, v1, v3, 3, v1, v2, v3});
//   }

//   Mesh3D<double, int> mesh(points, cell2vtx, cell_face_vtx);
//   mesh.outputVTU("tetgen.vtu");

//   /////////////////////////////////////////////////////////////////////////////

//   std::vector<std::array<double, 3>> ico_vtxs_array;
//   const double center = 0.5;
//   for (const auto &vtx : ico_vtxs) {
//     ico_vtxs_array.push_back(
//         {vtx[0] + center, vtx[1] + center, vtx[2] + center});
//   }

//   for (const auto &face : tmp) {
//     const auto &p1 = ico_vtxs[face[0]];
//     const auto &p2 = ico_vtxs[face[1]];
//     const auto &p3 = ico_vtxs[face[2]];

//     Eigen::Vector3d x0 = (p1 + p2 + p3) / 3;
//     x0.normalize();
//     const Eigen::Vector3d v1 = p2 - p1;
//     const Eigen::Vector3d v2 = p3 - p1;
//     Eigen::Vector3d normal = v1.cross(v2);
//     normal.normalize();
//     std::cout << std::scientific << std::setprecision(4);
//     // check that the orientation of vertexes on face is consistent
//     std::cout << "The normal vector to the plane is: " << normal.transpose()
//               << " | " << (normal + x0).norm() << std::endl;
//   }

//   geometry::Cell3D<double, uint32_t> cell(utmp, ico_vtxs_array);

//   uint32_t max_deg = 8;
//   const auto [vol_ints, _] = qfree::quadratureFree3D<true, false>(cell,
//   max_deg);

//   for (uint32_t i = 0; i < max_deg; ++i) {
//     for (uint32_t j = 0; j < max_deg; ++j) {
//       for (uint32_t k = 0; k < max_deg; ++k) {
//         if (i + j + k > max_deg) {
//           continue;
//         }
//         const double qfree_integral = vol_ints(i, j, k);
//         // qfree integral
//         std::cout << i << " " << j << " " << k << " | " << qfree_integral;

//         // tesselation integral
//         {
//           const auto &qrule =
//               vulpes::qrule::getTetrahedronTabledQuadrature(max_deg + 1);

//           double integral = 0.0;

//           for (int l = 0; l < out.numberoftetrahedra; ++l) {
//             const auto id1 = out.tetrahedronlist[l * 4];
//             const auto id2 = out.tetrahedronlist[l * 4 + 1];
//             const auto id3 = out.tetrahedronlist[l * 4 + 2];
//             const auto id4 = out.tetrahedronlist[l * 4 + 3];
//             //
//             const double x1 = out.pointlist[id1 * 3 + 0] + center;
//             const double y1 = out.pointlist[id1 * 3 + 1] + center;
//             const double z1 = out.pointlist[id1 * 3 + 2] + center;
//             const double x2 = out.pointlist[id2 * 3 + 0] + center;
//             const double y2 = out.pointlist[id2 * 3 + 1] + center;
//             const double z2 = out.pointlist[id2 * 3 + 2] + center;
//             const double x3 = out.pointlist[id3 * 3 + 0] + center;
//             const double y3 = out.pointlist[id3 * 3 + 1] + center;
//             const double z3 = out.pointlist[id3 * 3 + 2] + center;
//             const double x4 = out.pointlist[id4 * 3 + 0] + center;
//             const double y4 = out.pointlist[id4 * 3 + 1] + center;
//             const double z4 = out.pointlist[id4 * 3 + 2] + center;
//             //
//             const double xx1 = x2 - x1;
//             const double yy1 = y2 - y1;
//             const double zz1 = z2 - z1;
//             const double xx2 = x3 - x1;
//             const double yy2 = y3 - y1;
//             const double zz2 = z3 - z1;
//             const double xx3 = x4 - x1;
//             const double yy3 = y4 - y1;
//             const double zz3 = z4 - z1;
//             //
//             // TODO: is this the best way to compute this determinant?
//             const double jac = std::abs(xx1 * (yy2 * zz3 - yy3 * zz2) -
//                                         yy1 * (xx2 * zz3 - xx3 * zz2) +
//                                         zz1 * (xx2 * yy3 - xx3 * yy2)) /
//                                8.0;
//             for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
//               const double x_ref = (qrule.nodes[q].point[0] + 1.0) / 2;
//               const double y_ref = (qrule.nodes[q].point[1] + 1.0) / 2;
//               const double z_ref = (qrule.nodes[q].point[2] + 1.0) / 2;
//               const double x = x1 + x_ref * xx1 + y_ref * xx2 + z_ref * xx3;
//               const double y = y1 + x_ref * yy1 + y_ref * yy2 + z_ref * yy3;
//               const double z = z1 + x_ref * zz1 + y_ref * zz2 + z_ref * zz3;

//               integral += qrule.nodes[q].weight * vmath::pow(x, i) *
//                           vmath::pow(y, j) * vmath::pow(z, k) * jac;
//             }
//           }
//           std::cout << " | " << std::abs(integral + qfree_integral);
//         }

//         // sukumar integration
//         {
//           const auto qrule_mpf =
//               vulpes::qrule::gmpGaussLegendreQuadrature(max_deg / 2 + 2,
//               512);
//           const auto qrule_tensor_mpf =
//               vulpes::qrule::buildTensorQuadrature<3>(qrule_mpf);
//           const auto qrule =
//           vulpes::qrule::castRule<double>(qrule_tensor_mpf); double integral
//           = 0.0;

//           for (const auto &face : cell.faces) {
//             const auto x0i = cell.coords[face[0]];
//             for (std::size_t l = 0; l < face.size(); ++l) {
//               const auto &v1 = cell.coords[face[l]];
//               const auto &v2 = cell.coords[face[(l + 1) % face.size()]];
//               const auto Vij6 = x0i.dot((v1 - x0i).cross(v2 - v1));

//               double loc_int = 0.0;
//               for (std::size_t q = 0; q < qrule.nodes.size(); ++q) {
//                 const double t = (qrule.nodes[q].point[0] + 1.0) / 2;
//                 const double r = (qrule.nodes[q].point[1] + 1.0) / 2;
//                 const double u = (qrule.nodes[q].point[2] + 1.0) / 2;

//                 const Point xyz = r * (t * (v1 * (1 - u) + v2 * u - x0i) +
//                 x0i);

//                 const double f_phi = vmath::pow(xyz[0], i) *
//                                      vmath::pow(xyz[1], j) *
//                                      vmath::pow(xyz[2], k);
//                 loc_int += (f_phi * r * r * t * qrule.nodes[q].weight);
//               }
//               integral += loc_int * Vij6;
//             }
//           }
//           integral = integral / 8.0;  // jacobian qrule
//           std::cout << " | " << std::abs(integral - qfree_integral)
//                     << std::endl;
//         }
//       }
//     }
//   }
// }

TEST(GeometryTest, V2Tetrahedralize) {
  using Point = Mesh3D<double, int>::SelfPoint;

  constexpr double PHI1 = .525731112119133606;
  constexpr double PHI2 = .850650808352039932;

  std::vector<Point> ico_vtxs = {
      {-PHI1, 0.0, PHI2}, {PHI1, 0.0, PHI2},   {-PHI1, 0.0, -PHI2},
      {PHI1, 0.0, -PHI2}, {0.0, PHI2, PHI1},   {0.0, PHI2, -PHI1},
      {0.0, -PHI2, PHI1}, {0.0, -PHI2, -PHI1}, {PHI2, PHI1, 0.0},
      {-PHI2, PHI1, 0.0}, {PHI2, -PHI1, 0.0},  {-PHI2, -PHI1, 0.0}};
  for (auto &pt : ico_vtxs) pt.array() += 0.5;

  datastructure::CrsMapUncompressed<int32_t> ico_faces = {
      {0, 4, 1},  {0, 9, 4},  {9, 5, 4},  {4, 5, 8},  {4, 8, 1},
      {8, 10, 1}, {8, 3, 10}, {5, 3, 8},  {5, 2, 3},  {2, 7, 3},
      {7, 10, 3}, {7, 6, 10}, {7, 11, 6}, {11, 0, 6}, {0, 1, 6},
      {6, 1, 10}, {9, 0, 11}, {9, 11, 2}, {9, 2, 5},  {7, 2, 11}};
  geometry::Cell3D<double, int32_t> cell(ico_faces, ico_vtxs);

  Tetrahedralization tetrify(cell);

  for (const auto &face : ico_faces) {
    const auto &p1 = ico_vtxs[face[0]];
    const auto &p2 = ico_vtxs[face[1]];
    const auto &p3 = ico_vtxs[face[2]];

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
      qfree::quadratureFree3D<true, false>(cell, max_deg);

  const auto qrule_tet = vulpes::qrule::castRule<double>(
      vulpes::qrule::getTetrahedronTabledQuadrature(max_deg + 1));
  const auto qrule_mpf =
      vulpes::qrule::gmpGaussLegendreQuadrature(max_deg / 2 + 2, 512);
  const auto qrule_tensor_mpf =
      vulpes::qrule::buildTensorQuadrature<3>(qrule_mpf);
  const auto qrule_gauss = vulpes::qrule::castRule<double>(qrule_tensor_mpf);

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
          const auto &tetras = tetrify.getTetrahedronList();
          const auto &points = tetrify.getPointList();
          for (int l = 0; l < tetrify.getNumTetrahedra(); ++l) {
            const Point p1 = points.col(tetras(0, l));
            Eigen::Matrix3d P;
            P.col(0) = points.col(tetras(1, l)) - p1;
            P.col(1) = points.col(tetras(2, l)) - p1;
            P.col(2) = points.col(tetras(3, l)) - p1;
            const double jac = std::abs(vmath::sarrus_det(P)) / 8.0;
            for (std::size_t q = 0; q < qrule_tet.nodes.size(); ++q) {
              Eigen::Map<const Point> qpt(qrule_tet.nodes[q].point.data());
              const Point qpt01 = (qpt / 2.0).array() + 0.5;
              const Point p = P * qpt01 + p1;
              integral += qrule_tet.nodes[q].weight * vmath::pow(p[0], i) *
                          vmath::pow(p[1], j) * vmath::pow(p[2], k) * jac;
            }
          }
          std::cout << " | " << std::abs(integral + qfree_integral);
        }

        // sukumar integration
        {
          double integral = 0.0;
          for (int face_id = 0; face_id < cell.faces.size(); ++face_id) {
            const auto face = cell.faces[face_id];
            const auto x0i = cell.coords[face[0]];
            for (int l = 0; l < face.size(); ++l) {
              const auto &v1 = cell.coords[face[l]];
              const auto &v2 = cell.coords[face[(l + 1) % face.size()]];
              const auto Vij6 = x0i.dot((v1 - x0i).cross(v2 - v1));

              double loc_int = 0.0;
              for (std::size_t q = 0; q < qrule_gauss.nodes.size(); ++q) {
                const double t = (qrule_gauss.nodes[q].point[0] + 1.0) / 2;
                const double r = (qrule_gauss.nodes[q].point[1] + 1.0) / 2;
                const double u = (qrule_gauss.nodes[q].point[2] + 1.0) / 2;

                const Point xyz = r * (t * (v1 * (1 - u) + v2 * u - x0i) + x0i);

                const double f_phi = vmath::pow(xyz[0], i) *
                                     vmath::pow(xyz[1], j) *
                                     vmath::pow(xyz[2], k);
                loc_int += (f_phi * r * r * t * qrule_gauss.nodes[q].weight);
              }
              integral += loc_int * Vij6;
            }
          }
          integral = integral / 8.0;  // jacobian qrule
          std::cout << " | " << std::abs(integral - qfree_integral)
                    << std::endl;
        }
      }
    }
  }
}

}  // namespace geometry
}  // namespace vulpes