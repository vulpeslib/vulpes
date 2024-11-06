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
#include <triangle.h>
#include <tetgen.h>

#include <chrono>
#include <cmath>

#include "vulpes/quadrature/gauss.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/simplex.hpp"
#include "vulpes/utils/vmath.hpp"

namespace vulpes {
namespace geometry {

TEST(GeometryTest, Triangulation) {
  struct triangulateio in, out;

  /* Define input points. */

  in.numberofpoints = 6;
  in.numberofpointattributes = 0;

  vulpes::qfree::Cell2D<double> cell;
  cell.vtxs.resize(2, in.numberofpoints);

  in.pointlist = cell.vtxs.data();
  for (int i = 0; i < in.numberofpoints; ++i) {
    double t = i / double(in.numberofpoints);
    cell.vtxs.coeffRef(0, i) = std::sin(t * 2 * M_PI) + 1.5;
    cell.vtxs.coeffRef(1, i) = std::cos(t * 2 * M_PI) + 1.5;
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

  out.pointlist = (TRI_REAL *)NULL; /* Not needed if -N switch used. */
  /* Not needed if -N switch used or number of point attributes is zero: */
  out.pointattributelist = (TRI_REAL *)NULL;
  out.pointmarkerlist = (int *)NULL; /* Not needed if -N or -B switch used. */
  out.trianglelist = (int *)NULL;    /* Not needed if -E switch used. */
  /* Not needed if -E switch used or number of triangle attributes is zero: */
  out.triangleattributelist = (TRI_REAL *)NULL;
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
  char options[] = "pzeqQ";
  ::triangulate(options, &in, &out, NULL);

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
  const auto [area_ints, edge_ints] = quadratureFree2D<false>(cell, max_deg);

  for (int i = 0; i < max_deg; ++i) {
    for (int j = 0; j < max_deg; ++j) {
      if (i + j > max_deg) {
        continue;
      }
      // qfree integral
      std::cout << i << " " << j << " | " << area_ints(i, j);
      // tesselation integral
      {
        const auto &qrule =
            vulpes::qrule::getTriangleTabledQuadrature(max_deg + 1);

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
        std::cout << " | "
                  << std::abs(integral + area_ints(i, j)) ;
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
            loc_int += 2 * A * qrule.nodes[q].weight * r * vmath::ipow(x, i) *
                       vmath::ipow(y, j) / 4.0;
          }
          integral += loc_int;
        }
        std::cout << " | " << std::abs(integral - area_ints(i, j));
      }
      std::cout << std::endl;
    }
  }
}

TEST(GeometryTest, Tetrahedralize) {
//     tetgenio in, out;
//   tetgenio::facet *f;
//   tetgenio::polygon *p;
//   int i;

//   // All indices start from 1.
//   in.firstnumber = 1;

//   in.numberofpoints = 8;
//   in.pointlist = new REAL[in.numberofpoints * 3];
//   in.pointlist[0]  = 0;  // node 1.
//   in.pointlist[1]  = 0;
//   in.pointlist[2]  = 0;
//   in.pointlist[3]  = 2;  // node 2.
//   in.pointlist[4]  = 0;
//   in.pointlist[5]  = 0;
//   in.pointlist[6]  = 2;  // node 3.
//   in.pointlist[7]  = 2;
//   in.pointlist[8]  = 0;
//   in.pointlist[9]  = 0;  // node 4.
//   in.pointlist[10] = 2;
//   in.pointlist[11] = 0;
//   // Set node 5, 6, 7, 8.
//   for (i = 4; i < 8; i++) {
//     in.pointlist[i * 3]     = in.pointlist[(i - 4) * 3];
//     in.pointlist[i * 3 + 1] = in.pointlist[(i - 4) * 3 + 1];
//     in.pointlist[i * 3 + 2] = 12;
//   }

//   in.numberoffacets = 6;
//   in.facetlist = new tetgenio::facet[in.numberoffacets];
//   in.facetmarkerlist = new int[in.numberoffacets];

//   // Facet 1. The leftmost facet.
//   f = &in.facetlist[0];
//   f->numberofpolygons = 1;
//   f->polygonlist = new tetgenio::polygon[f->numberofpolygons];
//   f->numberofholes = 0;
//   f->holelist = NULL;
//   p = &f->polygonlist[0];
//   p->numberofvertices = 4;
//   p->vertexlist = new int[p->numberofvertices];
//   p->vertexlist[0] = 1;
//   p->vertexlist[1] = 2;
//   p->vertexlist[2] = 3;
//   p->vertexlist[3] = 4;
  
//   // Facet 2. The rightmost facet.
//   f = &in.facetlist[1];
//   f->numberofpolygons = 1;
//   f->polygonlist = new tetgenio::polygon[f->numberofpolygons];
//   f->numberofholes = 0;
//   f->holelist = NULL;
//   p = &f->polygonlist[0];
//   p->numberofvertices = 4;
//   p->vertexlist = new int[p->numberofvertices];
//   p->vertexlist[0] = 5;
//   p->vertexlist[1] = 6;
//   p->vertexlist[2] = 7;
//   p->vertexlist[3] = 8;

//   // Facet 3. The bottom facet.
//   f = &in.facetlist[2];
//   f->numberofpolygons = 1;
//   f->polygonlist = new tetgenio::polygon[f->numberofpolygons];
//   f->numberofholes = 0;
//   f->holelist = NULL;
//   p = &f->polygonlist[0];
//   p->numberofvertices = 4;
//   p->vertexlist = new int[p->numberofvertices];
//   p->vertexlist[0] = 1;
//   p->vertexlist[1] = 5;
//   p->vertexlist[2] = 6;
//   p->vertexlist[3] = 2;

//   // Facet 4. The back facet.
//   f = &in.facetlist[3];
//   f->numberofpolygons = 1;
//   f->polygonlist = new tetgenio::polygon[f->numberofpolygons];
//   f->numberofholes = 0;
//   f->holelist = NULL;
//   p = &f->polygonlist[0];
//   p->numberofvertices = 4;
//   p->vertexlist = new int[p->numberofvertices];
//   p->vertexlist[0] = 2;
//   p->vertexlist[1] = 6;
//   p->vertexlist[2] = 7;
//   p->vertexlist[3] = 3;

//   // Facet 5. The top facet.
//   f = &in.facetlist[4];
//   f->numberofpolygons = 1;
//   f->polygonlist = new tetgenio::polygon[f->numberofpolygons];
//   f->numberofholes = 0;
//   f->holelist = NULL;
//   p = &f->polygonlist[0];
//   p->numberofvertices = 4;
//   p->vertexlist = new int[p->numberofvertices];
//   p->vertexlist[0] = 3;
//   p->vertexlist[1] = 7;
//   p->vertexlist[2] = 8;
//   p->vertexlist[3] = 4;

//   // Facet 6. The front facet.
//   f = &in.facetlist[5];
//   f->numberofpolygons = 1;
//   f->polygonlist = new tetgenio::polygon[f->numberofpolygons];
//   f->numberofholes = 0;
//   f->holelist = NULL;
//   p = &f->polygonlist[0];
//   p->numberofvertices = 4;
//   p->vertexlist = new int[p->numberofvertices];
//   p->vertexlist[0] = 4;
//   p->vertexlist[1] = 8;
//   p->vertexlist[2] = 5;
//   p->vertexlist[3] = 1;

//   // Set 'in.facetmarkerlist'

//   in.facetmarkerlist[0] = -1;
//   in.facetmarkerlist[1] = -2;
//   in.facetmarkerlist[2] = 0;
//   in.facetmarkerlist[3] = 0;
//   in.facetmarkerlist[4] = 0;
//   in.facetmarkerlist[5] = 0;

//   // Output the PLC to files 'barin.node' and 'barin.poly'.
//   in.save_nodes("barin");
//   in.save_poly("barin");

//   // Tetrahedralize the PLC. Switches are chosen to read a PLC (p),
//   //   do quality mesh generation (q) with a specified quality bound
//   //   (1.414), and apply a maximum volume constraint (a0.1).

//   tetgenbehavior b;
//   b.parse_commandline("pq1.414a0.1");
//   tetrahedralize(&b, &in, &out);

//   // Output mesh to files 'barout.node', 'barout.ele' and 'barout.face'.
//   out.save_nodes("barout");
//   out.save_elements("barout");
//   out.save_faces("barout");
}

}  // namespace geometry
}  // namespace vulpes