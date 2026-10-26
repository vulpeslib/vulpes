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

#ifndef VULPES_GEOMETRY_SIMPLEXIFY_HPP_
#define VULPES_GEOMETRY_SIMPLEXIFY_HPP_

#include <memory>
#include <vector>

#include <Eigen/Core>

#include <tetgen.h>
#include <triangle.h>

#include "vulpes/geometry/traits.hpp"
#include "vulpes/quadrature/qfree.hpp"

namespace vulpes {
namespace geometry {

/**
 * @class Triangulation
 * @brief Performs triangulation of a 2D cell using the Triangle library.
 *
 * This class handles the generation of a triangulation for a given 2D cell
 * and provides access to the resulting points and triangles. It leverages
 * the Triangle library [https://www.cs.cmu.edu/~quake/triangle.html] under the
 * hood for computational geometry operations.
 */
class Triangulation {
 public:
  /**
   * @typedef float_t
   * @brief Defines the floating-point type used in the Triangle library.
   */
  using float_t = triangle::REAL;
  /**
   * @typedef index_t
   * @brief Defines the integer type used in the Triangle library.
   */
  using index_t = int32_t;
  static constexpr int32_t dim = 2;
  using PointType = const Eigen::Vector<float_t, dim>;
  using PointsType = const Eigen::Matrix<float_t, dim, -1>;
  using SimplexesType = const Eigen::Matrix<index_t, dim + 1, -1>;
  using SubsimplexesType = const Eigen::Matrix<index_t, dim, -1>;
  using PointsViewType = Eigen::Map<PointsType>;
  using SimplexesViewType = Eigen::Map<SimplexesType>;
  using SubsimplexesViewType = Eigen::Map<SubsimplexesType>;

  static const triangle::behavior s_triangle_default_options;

  /**
   * @brief Static constant defining the size of the static buffer for avoiding
   * dynamic allocation of segment lists. The enumeration is always the same
   * since the cell already provides the vertices in the correct order
   */
  static constexpr index_t s_buffer_size = 256;

  /**
   * @brief Constructs a Triangulation object for a given 2D cell.
   *
   * @param cell A 2D cell to be triangulated, represented by
   * `geometry::Cell2D`.
   * @param options Triangle library options
   */
  explicit Triangulation(
      const geometry::Cell2D<float_t>& cell,
      triangle::behavior options = s_triangle_default_options);
  /**
   * @brief Destructor for the Triangulation class.
   *
   * Cleans up the resources allocated by the Triangle library.
   */
  ~Triangulation();

  /**
   * @brief Gets the number of triangles in the triangulation.
   *
   * @return The total number of triangles generated.
   */
  index_t getNumTriangles() const { return m_out.numberoftriangles; }
  /**
   * @brief Gets the number of points in the triangulation.
   *
   * @return The total number of points in the triangulation.
   */
  index_t getNumPoints() const { return m_out.numberofpoints; }
  /**
   * @brief Gets the list of points in the triangulation.
   *
   * The points are represented as a 2xN Eigen matrix where each column is a
   * point (x, y).
   *
   * @return A reference to an Eigen::Map representing the point list.
   */
  const PointsViewType& getPointList() const { return *m_point_list; }
  /**
   * @brief Gets the list of triangles in the triangulation.
   *
   * The triangles are represented as a 3xM Eigen matrix where each column
   * contains the indices of the three vertices of a triangle.
   *
   * @return A reference to an Eigen::Map representing the triangle list.
   */
  const SimplexesViewType& getTriangleList() const { return *m_triangle_list; }

  /**
   * @brief Gets the list of edges of the boundary of the triangulation.
   */
  const SubsimplexesViewType& getSurfaceSegmentList() const {
    return *m_surface_segment_list;
  }

  /**
   * @brief Gets a reference to the cell
   */
  const auto& cell() const { return m_cell; }

 protected:
  /**
   * @brief The input 2D geometric cell for triangulation.
   */
  const geometry::Cell2D<float_t>& m_cell;

  /**
   * @brief Input structure for the Triangle library.
   */
  struct triangle::triangulateio m_in;
  /**
   * @brief Output structure for the Triangle library.
   */
  struct triangle::triangulateio m_out;

  /**
   * @brief Dynamic buffer where we store the segment list. It is used only if
   * the static buffer is not large enough.
   */
  std::vector<index_t> m_segmentlist;
  /**
   * @brief Static buffer where we store the segment list.
   */
  index_t m_static_segmentlist[s_buffer_size] = {
      0,   1,   1,   2,   2,   3,   3,   4,   4,   5,   5,   6,   6,   7,   7,
      8,   8,   9,   9,   10,  10,  11,  11,  12,  12,  13,  13,  14,  14,  15,
      15,  16,  16,  17,  17,  18,  18,  19,  19,  20,  20,  21,  21,  22,  22,
      23,  23,  24,  24,  25,  25,  26,  26,  27,  27,  28,  28,  29,  29,  30,
      30,  31,  31,  32,  32,  33,  33,  34,  34,  35,  35,  36,  36,  37,  37,
      38,  38,  39,  39,  40,  40,  41,  41,  42,  42,  43,  43,  44,  44,  45,
      45,  46,  46,  47,  47,  48,  48,  49,  49,  50,  50,  51,  51,  52,  52,
      53,  53,  54,  54,  55,  55,  56,  56,  57,  57,  58,  58,  59,  59,  60,
      60,  61,  61,  62,  62,  63,  63,  64,  64,  65,  65,  66,  66,  67,  67,
      68,  68,  69,  69,  70,  70,  71,  71,  72,  72,  73,  73,  74,  74,  75,
      75,  76,  76,  77,  77,  78,  78,  79,  79,  80,  80,  81,  81,  82,  82,
      83,  83,  84,  84,  85,  85,  86,  86,  87,  87,  88,  88,  89,  89,  90,
      90,  91,  91,  92,  92,  93,  93,  94,  94,  95,  95,  96,  96,  97,  97,
      98,  98,  99,  99,  100, 100, 101, 101, 102, 102, 103, 103, 104, 104, 105,
      105, 106, 106, 107, 107, 108, 108, 109, 109, 110, 110, 111, 111, 112, 112,
      113, 113, 114, 114, 115, 115, 116, 116, 117, 117, 118, 118, 119, 119, 120,
      120, 121, 121, 122, 122, 123, 123, 124, 124, 125, 125, 126, 126, 127, 127,
      0};

  /**
   * @brief Unique pointer to an Eigen::Map representing the list of points in
   * the triangulation.
   *
   * The data is generated by Triangle in m_out
   */
  std::unique_ptr<PointsViewType> m_point_list;
  /**
   * @brief Unique pointer to an Eigen::Map representing the list of triangles
   * in the triangulation.
   *
   * The data is generated by Triangle in m_out.
   */
  std::unique_ptr<SimplexesViewType> m_triangle_list;
  /**
   * @brief Unique pointer to an Eigen::Map representing the list of edges
   * in the boundary of the triangulation.
   *
   * The data is a view to m_in.segmentlist.
   */
  std::unique_ptr<SubsimplexesViewType> m_surface_segment_list;
};

/**
 * @class Tetrahedralization
 * @brief Performs tetrahedralization of a 3D cell using the TetGen library.
 *
 * This class generates a tetrahedral mesh for a given 3D cell and provides
 * access to the resulting points and tetrahedra. It leverages the TetGen
 * library [http://wias-berlin.de/software/tetgen/] under the hood for 3D
 * computational geometry operations.
 */
class Tetrahedralization {
 public:
  /**
   * @typedef float_t
   * @brief Defines the floating-point type used in the TetGen library.
   */
  using float_t = tetgen::REAL;
  /**
   * @typedef index_t
   * @brief Defines the integer type used in the TetGen library.
   */
  using index_t = int32_t;
  static constexpr int32_t dim = 3;
  using PointType = const Eigen::Vector<float_t, dim>;
  using PointsType = const Eigen::Matrix<float_t, dim, -1>;
  using SimplexesType = const Eigen::Matrix<index_t, dim + 1, -1>;
  using SubsimplexesType = const Eigen::Matrix<index_t, dim, -1>;
  using PointsViewType = Eigen::Map<PointsType>;
  using SimplexesViewType = Eigen::Map<SimplexesType>;
  using SubsimplexesViewType = Eigen::Map<SubsimplexesType>;

  static const tetgen::tetgenbehavior s_tetgen_default_options;
  /**
   * @brief Static constant defining the size of the static buffer for avoiding
   * dynamic allocation of facet and polygon lists.
   */
  static constexpr index_t s_static_buffer_size = 256;

  /**
   * @brief Constructs a Tetrahedralization object for a given 3D cell.
   *
   * Initializes the tetrahedralization process for the provided 3D geometric
   * cell.
   *
   * @param cell A 3D cell to be tetrahedralized, represented by
   * `geometry::Cell3D`.
   * @param reconstruct_boundary For every triangular face of each tetrahedron
   * in the tessellation, identify the corresponding face of the cell to which
   * it belongs.
   * @param options Tetgen library options
   */
  explicit Tetrahedralization(
      const geometry::Cell3D<float_t, index_t>& cell,
      bool reconstruct_boundary = false,
      tetgen::tetgenbehavior options = s_tetgen_default_options);

  /**
   * @brief Gets the number of points in the tetrahedralization.
   *
   * @return The total number of points in the tetrahedralization.
   */
  index_t getNumPoints() const { return m_out.numberofpoints; }
  /**
   * @brief Gets the number of tetrahedra in the tetrahedralization.
   *
   * @return The total number of tetrahedra generated.
   */
  index_t getNumTetrahedra() const { return m_out.numberoftetrahedra; }
  /**
   * @brief Gets the list of points in the tetrahedralization.
   *
   * The points are represented as a 3xN Eigen matrix where each column is a
   * point (x, y, z).
   *
   * @return A reference to an Eigen::Map representing the point list.
   */
  const PointsViewType& getPointList() const { return *m_point_list; }
  /**
   * @brief Gets the list of tetrahedra in the tetrahedralization.
   *
   * The tetrahedra are represented as a 4xM Eigen matrix where each column
   * contains the indices of the four vertices of a tetrahedron.
   *
   * @return A reference to an Eigen::Map representing the tetrahedron list.
   */
  const SimplexesViewType& getTetrahedronList() const {
    return *m_tetrahedra_list;
  }

  /**
   * @brief Gets a reference to the cell
   */
  const auto& cell() const { return m_cell; }

  /**
   * @brief Gets the list of triangles of the boundary of the tetrahedralization
   * for a certain face.
   *
   * @note this information is available only after `reconstructBoundaries` has
   * been called
   */
  const auto getTriangleListFacet(index_t face_id) const {
    return Eigen::Map<const Eigen::Matrix<index_t, dim, -1>>(
        m_faces_subsimplexes.data() +
            static_cast<std::ptrdiff_t>(
                3 * m_num_subfaces_per_face_cumsum[face_id]),
        3, m_num_subfaces_per_face[face_id]);
  }

 protected:
  /**
   * @brief Find out which faces (triangles) of the tetrahedrons that compose
   * the tetrahedralization are on the boundary of the cell
   */
  void reconstructBoundaries();
  /**
   * @brief The input 3D geometric cell for tetrahedralization.
   */
  const geometry::Cell3D<float_t, index_t>& m_cell;

  /**
   * @brief Input structure for the TetGen library.
   */
  tetgen::tetgenio m_in;
  /**
   * @brief Output structure for the TetGen library.
   */
  tetgen::tetgenio m_out;

  /**
   * @brief Dynamic buffer for storing the list of facets in the
   * tetrahedralization. This is used only if the static buffer is not large
   * enough.
   */
  std::vector<tetgen::tetgenio::facet> m_facelist;
  /**
   * @brief Dynamic buffer for storing the list of polygons in the
   * tetrahedralization. This is used only if the static buffer is not large
   * enough.
   */
  std::vector<tetgen::tetgenio::polygon> m_polygons;
  /**
   * @brief Boundary markers are tags (integers) used mainly to identify which
   * entities are associated with which boundary element of the input PLC. We
   * use it to reconstruct to which face each triface belongs to
   */
  std::vector<int32_t> m_facetmarkerlist;
  /**
   * @brief Static buffer for storing the list of facets in the
   * tetrahedralization.
   */
  static tetgen::tetgenio::facet s_facelist[s_static_buffer_size];
  /**
   * @brief Static buffer for storing the list of polygons in the
   * tetrahedralization.
   */
  static tetgen::tetgenio::polygon s_polygons[s_static_buffer_size];

  /**
   * @brief Unique pointer to an Eigen::Map representing the list of points in
   * the tetrahedralization. The data is generated by TetGen in `m_out`.
   */
  std::unique_ptr<PointsViewType> m_point_list;
  /**
   * @brief Unique pointer to an Eigen::Map representing the list of tetrahedra
   * in the tetrahedralization. The data is generated by TetGen in `m_out`.
   */
  std::unique_ptr<SimplexesViewType> m_tetrahedra_list;

  /**
   * @brief Number of triangles in each face of the cell
   */
  std::vector<index_t> m_num_subfaces_per_face;
  /**
   * @brief Cumulative number of triangles in each face of the cell
   *
   * Needed to create the Eigen::Map from a contiguous buffer
   */
  std::vector<index_t> m_num_subfaces_per_face_cumsum;
  /**
   * @brief Triangles in each face of the cell
   *
   * For sake of performance the triangles are saved as indices in a contiguous
   * buffer, to extract them we use `m_num_subfaces_per_face` and
   * `m_num_subfaces_per_face_cumsum`
   */
  Eigen::Matrix<index_t, 3, -1> m_faces_subsimplexes;
};

/**
 * @class Simplexify
 * @brief A templated class that simplifies a geometric cell into simplices
 * (triangles or tetrahedra).
 *
 * This class provides a unified interface for performing either 2D
 * triangulation or 3D tetrahedralization, depending on the dimension (`Dim`) of
 * the input cell. It leverages the `Triangulation` class for 2D cases and the
 * `Tetrahedralization` class for 3D cases.
 *
 * @tparam Dim The dimension of the input cell. Must be 2 (for 2D) or 3 (for
 * 3D).
 * @tparam Enable SFINAE helper to restrict the template parameter to valid
 * dimensions.
 */
template <
    std::size_t Dim,
    typename = std::enable_if_t<(Dim == 2) || (Dim == 3)>>
class Simplexify {
 public:
  /**
   * @typedef SimplexifyEngine
   * @brief The engine used for simplex generation, determined by the dimension.
   *
   * If `Dim` is 2, this is an alias for `Triangulation`.
   * If `Dim` is 3, this is an alias for `Tetrahedralization`.
   */
  using SimplexifyEngine =
      std::conditional_t<Dim == 2, Triangulation, Tetrahedralization>;

  using float_t = SimplexifyEngine::float_t;
  using index_t = SimplexifyEngine::index_t;
  static constexpr int32_t dim = SimplexifyEngine::dim;
  using PointsType = SimplexifyEngine::PointsType;
  using SimplexesType = SimplexifyEngine::SimplexesType;
  using PointsViewType = SimplexifyEngine::PointsViewType;
  using SimplexesViewType = SimplexifyEngine::SimplexesViewType;

  /**
   * @brief Constructs a simplexification for the given geometric cell.
   *
   * The appropriate simplexification engine (`Triangulation` or
   * `Tetrahedralization`) is initialized based on the dimension of the input
   * cell.
   *
   * @param cell A geometric cell to be simplexified, represented by
   * `geometry::Cell<Dim, float_t, index_t>`.
   */
  template <typename T = void, typename = std::enable_if_t<Dim == 2, T>>
  explicit Simplexify(
      const geometry::Cell<2, float_t, index_t>& cell, bool /*unused*/ = false)
      : m_engine(cell) {}

  /**
   * @brief Constructs a simplexification for the given geometric cell.
   *
   * The appropriate simplexification engine (`Triangulation` or
   * `Tetrahedralization`) is initialized based on the dimension of the input
   * cell.
   *
   * @param cell A geometric cell to be simplexified, represented by
   * `geometry::Cell<Dim, float_t, index_t>`.
   * @param reconstruct_boundaries Boolean indicating the necessity to find
   * which faces of the tetrahedrons belong to the boundary of the cell
   */
  template <typename T = void, typename = std::enable_if_t<Dim == 3, T>>
  explicit Simplexify(
      const geometry::Cell<3, float_t, index_t>& cell,
      bool reconstruct_boundaries = false)
      : m_engine(cell, reconstruct_boundaries) {}

  /**
   * @brief List the sub-simplexes (segments in 2D or triangles in 3D) that make
   * a certain face in the simplixification
   */
  auto getSubsimplexesListFacet(index_t face_id) const {
    if constexpr (Dim == 2) {
      // this supposes that the first points in m_out are a copy of the points
      // in m_in
      return Eigen::Vector2i{face_id, (face_id + 1) % m_engine.cell().nfaces()};
    }
    if constexpr (Dim == 3) {
      return m_engine.getTriangleListFacet(face_id);
    }
  };

  /**
   * @brief Gets the number of points in the simplexification.
   *
   * @return The total number of points in the generated simplices.
   */
  index_t getNumPoints() const { return m_engine.getNumPoints(); }

  /**
   * @brief Gets the number of simplices in the simplexification.
   *
   * Depending on the dimension, this corresponds to:
   * - Number of triangles (for 2D).
   * - Number of tetrahedra (for 3D).
   *
   * @return The total number of simplices generated.
   */
  index_t getNumSimplexes() const {
    if constexpr (Dim == 2) {
      return m_engine.getNumTriangles();
    } else if constexpr (Dim == 3) {
      return m_engine.getNumTetrahedra();
    } else {
      static_assert(Dim * 0, "Not Implemented");
      return -1;
    }
  }

  /**
   * @brief Gets the list of points in the simplexification.
   *
   * The points are represented as an appropriate container or view type
   * (`PointsViewType`) based on the underlying simplexification engine.
   *
   * @return A reference to a view of the point list.
   */
  const PointsViewType& getPointList() const { return m_engine.getPointList(); }

  /**
   * @brief Gets the list of simplices in the simplexification.
   *
   * Depending on the dimension, this corresponds to:
   * - A list of triangles (for 2D).
   * - A list of tetrahedra (for 3D).
   *
   * The simplices are represented as an appropriate container or view type
   * (`SimplexesViewType`) based on the underlying simplexification engine.
   *
   * @return A reference to a view of the simplex list.
   */
  const SimplexesViewType& getSimplexesList() const {
    if constexpr (Dim == 2) {
      return m_engine.getTriangleList();
    } else if constexpr (Dim == 3) {
      return m_engine.getTetrahedronList();
    } else {
      static_assert(Dim * 0, "Not Implemented");
    }
  }

 protected:
  SimplexifyEngine m_engine;
};

}  // namespace geometry
}  // namespace vulpes

#endif  // VULPES_GEOMETRY_SIMPLEXIFY_HPP_
