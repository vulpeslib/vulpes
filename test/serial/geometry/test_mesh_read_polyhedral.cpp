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

// Regression against reference snapshots generated with VTK 9.3.0.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/LU>

#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qfree.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace {
namespace geometry = vulpes::geometry;
namespace qfree = vulpes::qfree;
namespace qrule = vulpes::qrule;
using geometry::Cell;
using geometry::CellInitBarycenter;
using geometry::CellInitBBox;
using geometry::CellInitDiameter;
using geometry::CellInitFaceDiameter;
using geometry::CellInitLocalMaps;
using geometry::CellInitMeasure;
using geometry::CellInitNormals;
using geometry::Simplexify;
using index_t = int32_t;
using Exp = std::array<index_t, 3>;
namespace fs = std::filesystem;

// One labelled record per line; connectivity is kept in its original order.
template <class R>
void row(std::ostream& out, const char* name, const R& r) {
  out << name << ' ' << r.size();
  for (const auto& x : r) {
    out << ' ' << x;
  }
  out << '\n';
}

template <class M>
void connectivity(std::ostream& out, const char* name, const M& m) {
  out << name << ' ' << m.size() << '\n';
  for (decltype(m.size()) i = 0; i < m.size(); ++i) {
    row(out, "row", m[i]);
  }
}

template <class Derived>
void matrix(
    std::ostream& out, const char* name, const Eigen::MatrixBase<Derived>& m) {
  out << name << ' ' << m.rows() << ' ' << m.cols();
  for (Eigen::Index i = 0; i < m.rows(); ++i) {
    for (Eigen::Index j = 0; j < m.cols(); ++j) {
      if (!std::isfinite(m(i, j))) {
        throw std::runtime_error("Nonfinite matrix entry");
      }
      out << ' ' << m(i, j);
    }
  }
  out << '\n';
}

double tolerance(double a, double b) {
  return 1e-10 + 1e-8 * std::max(std::abs(a), std::abs(b));
}

void check(double a, double b, const char* what) {
  if (!std::isfinite(a) || !std::isfinite(b) ||
      std::abs(a - b) > tolerance(a, b)) {
    throw std::runtime_error(
        std::string(what) + ": " + std::to_string(a) + " vs " +
        std::to_string(b));
  }
}

std::vector<Exp> powers(int degree) {
  std::vector<Exp> result;
  for (index_t a = 0; a <= degree; ++a) {
    for (index_t b = 0; b <= degree - a; ++b) {
      for (index_t c = 0; c <= degree - a - b; ++c) {
        result.push_back({a, b, c});
      }
    }
  }
  return result;
}

template <int D>
using Vec = Eigen::Matrix<double, D, 1>;

template <int S, class Points, class Indices>
std::vector<double> integrate(
    const Points& points,
    const Indices& simplices,
    const std::vector<Exp>& exponents) {
  const auto rule = qrule::QuadratureLibrary<S, double>::getRule(
      qrule::QuadratureElemType::Simplex, 5);
  std::vector<double> result(exponents.size(), 0.0);
  for (Eigen::Index t = 0; t < simplices.cols(); ++t) {
    const Vec<3> p = points.col(simplices(0, t));
    Eigen::Matrix<double, 3, S> jacobian_matrix;
    for (int j = 0; j < S; ++j) {
      jacobian_matrix.col(j) = points.col(simplices(j + 1, t)) - p;
    }
    double jacobian = 0.0;
    if constexpr (S == 3) {
      jacobian = std::abs(jacobian_matrix.determinant());
    } else {
      jacobian = jacobian_matrix.col(0).cross(jacobian_matrix.col(1)).norm();
    }
    for (const auto& q : rule->nodes) {
      const Vec<3> x =
          p + jacobian_matrix * Eigen::Map<const Vec<S>>(q.point.data());
      for (size_t k = 0; k < exponents.size(); ++k) {
        double v = jacobian * q.weight;
        for (int j = 0; j < 3; ++j) {
          v *= std::pow(x[j], exponents[k][j]);
        }
        result[k] += v;
      }
    }
  }
  return result;
}

template <class Mesh>
void snapshot(const Mesh& mesh, std::ostream& out) {
  const auto& points = mesh.getVertexes();
  const auto& facet_vertices = mesh.getFacetToVtxMap();
  const auto& facet_cells = mesh.getFacetToCellMap();
  const auto& cell_facets = mesh.getCellToFacetMap();
  out << "dimension " << 3 << "\nvertices " << points.size() << "\nfacets "
      << facet_vertices.size() << "\ncells " << mesh.numCells() << '\n';
  for (const auto& p : points) {
    matrix(out, "vertex", p);
  }
  connectivity(out, "cell_vertices", mesh.getCellToVtxMap());
  connectivity(out, "cell_facets", cell_facets);
  connectivity(out, "facet_vertices", facet_vertices);
  connectivity(out, "facet_cells", facet_cells);
  connectivity(out, "vertex_cells", mesh.getVtxToCellMap());
  connectivity(out, "dual_graph", mesh.getDualMap());
  const auto& edge_vertices = mesh.getEdgeToVtxMap();
  connectivity(out, "edge_vertices", edge_vertices);
  connectivity(out, "edge_cells", mesh.getEdgeToCellMap());
  connectivity(out, "cell_edges", mesh.getCellToEdgeMap());
  for (const auto& e : edge_vertices) {
    out << "edge_length " << (points[e[0]] - points[e[1]]).norm() << '\n';
  }
  for (int d = 0; d <= 3; ++d) {
    const auto& tags = mesh.getMeshTags().tags[d];
    std::map<std::string, std::vector<index_t>> ordered(
        tags.begin(), tags.end());
    for (const auto& [name, values] : ordered) {
      out << "tag " << d << ' ' << std::quoted(name) << '\n';
      row(out, "values", values);
    }
  }
  const auto exponents = powers(4), basis = powers(2);
  double total = 0, boundary = 0;
  for (index_t c = 0; c < mesh.numCells(); ++c) {
    out << "cell " << c << '\n';
    Cell<3, double, index_t> cell(
        mesh, c,
        CellInitNormals | CellInitLocalMaps | CellInitBBox | CellInitDiameter |
            CellInitMeasure | CellInitBarycenter | CellInitFaceDiameter);
    if (!(cell.measure() > 0)) {
      throw std::runtime_error("Nonpositive cell measure");
    }
    total += cell.measure();
    out << "measure " << cell.measure() << "\ndiameter " << cell.diameter()
        << "\nfrontier_measure " << cell.frontierMeasure() << '\n';
    matrix(out, "cell_points", cell.vtxs());
    matrix(out, "barycenter", cell.barycenter());
    matrix(out, "bbox", cell.bbox());
    matrix(out, "normals", cell.normals());
    matrix(out, "face_measures", cell.faceMeasures());
    matrix(out, "face_diameters", cell.faceDiam());
    connectivity(out, "local_faces", cell.faces());
    std::map<std::pair<index_t, index_t>, std::pair<int, int>> incidence;
    for (index_t f = 0; f < cell.nfaces(); ++f) {
      const auto face = cell.faces()[f];
      for (decltype(face.size()) j = 0; j < face.size(); ++j) {
        const index_t a = face[j], b = face[(j + 1) % face.size()];
        auto& count = incidence[{std::min(a, b), std::max(a, b)}];
        ++count.first;
        count.second += a < b ? 1 : -1;
      }
    }
    for (const auto& [edge, count] : incidence) {
      if (count.first != 2 || count.second != 0) {
        throw std::runtime_error(
            "Open or inconsistently oriented cell boundary");
      }
    }
    Simplexify<3> simplex(cell, true);
    const auto& simplex_points = simplex.getPointList();
    const auto simplex_volume_moments =
        integrate<3>(simplex_points, simplex.getSimplexesList(), exponents);
    row(out, "simplex_volume_moments", simplex_volume_moments);
    const auto [volume_moments, face_moments] =
        qfree::integrateMonomialsQFree3D<true, false>(cell, index_t{4});
    const auto compare_moments = [&](const auto& simplex_moments,
                                     auto qfree_moment, const char* message) {
      std::vector<double> values;
      for (size_t k = 0; k < exponents.size(); ++k) {
        const auto [a, b, d] = exponents[k];
        const double v = qfree_moment(a, b, d);
        check(v, simplex_moments[k], message);
        values.push_back(v);
      }
      return values;
    };
    const auto qfree_volume_moments = compare_moments(
        simplex_volume_moments,
        [&](index_t a, index_t b, index_t d) {
          return volume_moments(a, b, d);
        },
        "Volume moment mismatch");
    std::map<Exp, double> moments;
    for (size_t k = 0; k < exponents.size(); ++k) {
      moments[exponents[k]] = qfree_volume_moments[k];
    }
    row(out, "qfree_volume_moments", qfree_volume_moments);
    check(moments.at({0, 0, 0}), cell.measure(), "Cell measure mismatch");
    Vec<3> flux = Vec<3>::Zero();
    double divergence = 0;
    for (index_t f = 0; f < cell.nfaces(); ++f) {
      out << "local_face " << f << '\n';
      const auto sub = simplex.getSubsimplexesListFacet(f);
      const auto simplex_face_moments =
          integrate<2>(simplex_points, sub, exponents);
      const auto qfree_face_moments = compare_moments(
          simplex_face_moments,
          [&](index_t a, index_t b, index_t d) {
            return face_moments(a, b, d, f);
          },
          "Face moment mismatch");
      row(out, "simplex_face_moments", simplex_face_moments);
      row(out, "qfree_face_moments", qfree_face_moments);
      const auto n = cell.normals().col(f);
      check(n.norm(), 1.0, "Normal norm");
      check(
          qfree_face_moments[0], cell.faceMeasures()[f],
          "Face measure mismatch");
      Vec<3> face_center;
      flux += qfree_face_moments[0] * n;
      for (int j = 0; j < 3; ++j) {
        Exp e{0, 0, 0};
        e[j] = 1;
        const auto k = std::find(exponents.begin(), exponents.end(), e) -
                       exponents.begin();
        divergence += n[j] * qfree_face_moments[k];
        face_center[j] = qfree_face_moments[k] / qfree_face_moments[0];
      }
      matrix(out, "face_barycenter", face_center);
      if (facet_cells[cell_facets[c][f]][1] == Mesh::UNDEF) {
        boundary += qfree_face_moments[0];
      }
    }
    matrix(out, "normal_flux", flux);
    out << "divergence_flux " << divergence << '\n';
    check(flux.norm(), 0.0, "Constant flux");
    check(divergence, 3 * cell.measure(), "Divergence theorem");
    // Degree-two physical monomial basis: local mass and stiffness matrices
    // derived from the integrated moments (not a separate FE assembly call).
    Eigen::MatrixXd mass(basis.size(), basis.size()), stiff = mass;
    for (size_t i = 0; i < basis.size(); ++i) {
      for (size_t j = 0; j < basis.size(); ++j) {
        Exp e{};
        for (int k = 0; k < 3; ++k) {
          e[k] = basis[i][k] + basis[j][k];
        }
        mass(i, j) = moments.at(e);
        stiff(i, j) = 0;
        for (int k = 0; k < 3; ++k) {
          if (basis[i][k] && basis[j][k]) {
            auto p = e;
            p[k] -= 2;
            stiff(i, j) += basis[i][k] * basis[j][k] * moments.at(p);
          }
        }
      }
    }
    matrix(out, "monomial_mass", mass);
    matrix(out, "monomial_stiffness", stiff);
  }
  out << "total_measure " << total << "\nboundary_measure " << boundary << '\n';
}

// Compare the schema-1 snapshot record by record. Integer and topology
// records are exact; floating-point records use absolute + relative tolerance.
// This deliberately also detects changes in entity ordering.
void compareSnapshots(std::istream& reference, std::istream& current) {
  const std::map<std::string, int> numeric_records{
      {"vertex", 2},
      {"edge_length", 0},
      {"measure", 0},
      {"diameter", 0},
      {"frontier_measure", 0},
      {"cell_points", 2},
      {"barycenter", 2},
      {"bbox", 2},
      {"normals", 2},
      {"face_measures", 2},
      {"face_diameters", 2},
      {"simplex_volume_moments", 1},
      {"qfree_volume_moments", 1},
      {"simplex_face_moments", 1},
      {"qfree_face_moments", 1},
      {"face_barycenter", 2},
      {"normal_flux", 2},
      {"divergence_flux", 0},
      {"monomial_mass", 2},
      {"monomial_stiffness", 2},
      {"total_measure", 0},
      {"boundary_measure", 0}};
  std::string expected, actual, context;
  size_t line = 0;
  while (std::getline(reference, expected)) {
    ++line;
    SCOPED_TRACE("Reference line " + std::to_string(line) + " " + context);
    ASSERT_TRUE(static_cast<bool>(std::getline(current, actual)))
        << "Current snapshot ended early";
    std::istringstream a(expected), b(actual);
    std::string label, other;
    ASSERT_TRUE(static_cast<bool>(a >> label));
    ASSERT_TRUE(static_cast<bool>(b >> other));
    ASSERT_EQ(label, other);
    if (label == "cell" || label == "local_face") {
      context = expected;
    }
    const auto it = numeric_records.find(label);
    if (it == numeric_records.end()) {
      ASSERT_EQ(expected, actual);
      continue;
    }
    for (int i = 0; i < it->second; ++i) {
      size_t x = 0, y = 0;
      ASSERT_TRUE(static_cast<bool>(a >> x));
      ASSERT_TRUE(static_cast<bool>(b >> y));
      ASSERT_EQ(x, y);
    }
    size_t entry = 0;
    std::string x, y;
    while (a >> x) {
      ASSERT_TRUE(static_cast<bool>(b >> y));
      size_t nx = 0, ny = 0;
      const double v = std::stod(x, &nx), w = std::stod(y, &ny);
      ASSERT_EQ(nx, x.size());
      ASSERT_EQ(ny, y.size());
      ASSERT_TRUE(std::isfinite(v) && std::isfinite(w));
      ASSERT_NEAR(v, w, tolerance(v, w)) << label << " entry " << entry;
      ++entry;
    }
    ASSERT_FALSE(static_cast<bool>(b >> y)) << "Extra numeric entry";
  }
  ASSERT_TRUE(reference.eof());
  ASSERT_FALSE(static_cast<bool>(std::getline(current, actual)))
      << "Extra record: " << actual;
}

void testMesh(const char* name) {
  const fs::path data = fs::path(VULPES_SOURCE_DIR) / "test/data/mesh";
  const auto input = data / name;
  const auto path = data / "vtk93_reference" / (input.stem().string() + ".txt");
  std::ifstream reference(path);
  ASSERT_TRUE(reference.is_open()) << path;
  std::string header;
  for (const std::string& expected :
       {std::string("schema 1"), std::string("vtk 9.3.0"),
        std::string("mesh ") + name}) {
    ASSERT_TRUE(static_cast<bool>(std::getline(reference, header)));
    ASSERT_EQ(header, expected);
  }
  std::stringstream current;
  current << std::setprecision(std::numeric_limits<double>::max_digits10);
  ASSERT_NO_THROW((snapshot(
      geometry::mesh3d::readVTU<double, index_t>(input.string()), current)));
  compareSnapshots(reference, current);
}

TEST(MeshReadPolyhedral, Tetra48) {
  testMesh("mesh_tet_48.vtu");
}
TEST(MeshReadPolyhedral, Agglomerated48) {
  testMesh("mesh_tet_48p.vtu");
}
TEST(MeshReadPolyhedral, Voronoi64) {
  testMesh("voro_cubes/Mesh_cube_poly_64.vtu");
}
}  // namespace
