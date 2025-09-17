// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#ifndef VULPES_GEOMETRY_AGGLOMERATION_GNN_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_AGGLOMERATION_GNN_AGGLOMERATION_HPP_

#include <torch/script.h>
#include <torch/torch.h>

#include <fstream>
#include <set>
#include <string>
#include <vector>

#include <Eigen/Dense>

#include <vtkCellArray.h>
#include <vtkCellData.h>
#include <vtkIntArray.h>
#include <vtkNew.h>
#include <vtkPoints.h>
#include <vtkPolyData.h>
#include <vtkSmartPointer.h>
#include <vtkUnstructuredGrid.h>
#include <vtkXMLPolyDataWriter.h>
#include <vtkXMLUnstructuredGridWriter.h>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/geometry/agglomeration/abs_agg_model.hpp"
#include "vulpes/geometry/agglomeration/gnn_graph.hpp"
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"

namespace vulpes {
namespace geometry {
/**
 * @brief Variants of pretrained GraphSAGE models supported by this backend.
 *
 * - Base: homogeneous feature set;
 * - Heterogeneous: feature set with material/region heterogeneity.
 */
enum class SAGEType { Base = 0, Heterogeneous };

/**
 * @brief Map mesh floating-point type to the corresponding Torch scalar type.
 * @tparam MeshFloatType Mesh floating-point type (float or double).
 */
template <typename MeshFloatType>
struct MeshToTorchFloat;

template <>
struct MeshToTorchFloat<float> {
  static constexpr torch::ScalarType type = torch::kFloat32;
};

template <>
struct MeshToTorchFloat<double> {
  static constexpr torch::ScalarType type = torch::kFloat64;
};
/**
 * @brief Map mesh index type to the corresponding Torch integer scalar type.
 * @tparam MeshIndexType Mesh index type (int32_t or int64_t).
 */
template <typename MeshIndexType>
struct MeshToTorchIndex;

template <>
struct MeshToTorchIndex<int32_t> {
  static constexpr torch::ScalarType type = torch::kInt32;
};

template <>
struct MeshToTorchIndex<int64_t> {
  static constexpr torch::ScalarType type = torch::kInt64;
};

/**
 * @brief GNN-based agglomeration model (GraphSAGE via TorchScript).
 *
 * Uses a pretrained TorchScript SAGE module to perform 2-way bisections on a
 * subgraph extracted from the input mesh's dual graph. This class implements
 * the @ref bisectSubGraph() primitive and inherits the high-level strategies
 * (e.g., BisectNRef, MultFactor, SegregateBisection) from
 * @ref AbstractAgglomerationModel.
 *
 * @tparam MeshType Concrete mesh type providing:
 *         - typedefs @c float_t, @c index_t, and static @c outer_dim;
 *         - geometry access (barycenters, measures, tags);
 *         - dual-graph access required by @ref GNNGraph.
 *
 * @note The TorchScript module must be compatible with the feature tensor and
 *       edge-index built by @ref GNNGraph. See @ref bisectGraph().
 */
template <typename MeshType>
class GNNAgglomeration : public AbstractAgglomerationModel<MeshType> {
 public:
  using ClassFloatType = typename AbstractAgglomerationModel<MeshType>::float_t;
  using ClassIndexType = typename AbstractAgglomerationModel<MeshType>::index_t;
  using MapType = typename AbstractAgglomerationModel<MeshType>::MapType;

  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  using CellType = Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>;
  using IndVec = typename AbstractAgglomerationModel<MeshType>::IndVec;
  using IndexTrackerType =
      typename AbstractAgglomerationModel<MeshType>::IndexTrackerType;

  using Module = torch::jit::script::Module;
  using ParamType = typename AbstractAgglomerationModel<MeshType>::ParamType;

  static constexpr torch::ScalarType TorchMeshFloatType =
      MeshToTorchFloat<MeshFloatType>::type;
  static constexpr torch::ScalarType TorchMeshIndexType =
      MeshToTorchIndex<MeshIndexType>::type;
  static constexpr torch::ScalarType TorchClassIndexType =
      MeshToTorchIndex<ClassIndexType>::type;

  constexpr static ClassIndexType dim = MeshType::outer_dim;

  /**
   * @brief Construct a GNN agglomerator.
   * @param name   Identifier or filesystem path to the TorchScript (.pt)
   * module.
   * @param SAGE_t Variant of SAGE model to load (see @ref SAGEType).
   *
   * @throw std::runtime_error if the model cannot be loaded.
   */

  GNNAgglomeration(const std::string& name, SAGEType SAGE_t);

  /**
   * @brief Agglomerate a mesh using a selected high-level strategy.
   *
   * Dispatches to the inherited strategies (e.g., BisectNRef, MultFactor)
   * while using the GNN as the bisection primitive.
   *
   * @param mesh        Input mesh.
   * @param method_type Strategy to apply (see @ref MethodType).
   * @param params      Strategy parameter (k, n_refs, or mult_fact).
   * @param return_hierarchy If true, returns all intermediate meshes from
   * recursive strategies. If false, returns only the final agglomerated mesh.
   * @param segregated_tag   If non-empty, specifies the mesh tag for segregated
   * agglomeration, where each tagged region is processed independently.
   * @param subset           Optional list of cell IDs to agglomerate. If empty,
   * the entire mesh is processed.
   * @return Agglomerated mesh.
   *
   * @see AbstractAgglomerationModel::agglomerate()
   */
  std::vector<MeshType> agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      bool return_hierarchy = true,
      const std::string& segregated_tag = "",
      const IndVec& subset = {}) override;

 private:
  /**
   * @brief Direct k-way partition is not supported by the GNN backend.
   * @throw std::runtime_error Always.
   */
  void directKWay(
      const MeshType& mesh,
      std::size_t n_groups,
      IndexTrackerType& indicator,
      const std::vector<bool>& agglomerate) override {
    throw std::runtime_error(
        "Method 'directKWay' does not exist for GNNAgglomeration");
  };

  /**
   * @brief Backend implementation of a single bisection operation.
   *
   * Given a set of cell IDs forming a subgraph, this function uses the GNN to
   * bisect the cells by checking if the probability is < 0.5
   *
   * @param mesh      The input mesh.
   * @param subgraph  A vector of cell IDs to be split.
   * @return A vector of binary labels (e.g., 0s and 1s) of the same size as
   * `subgraph`, assigning each cell to one of the two new partitions.
   */
  IndVec bisectSubGraph(const MeshType& mesh, const IndVec& subgraph) override;

  /**
   * @brief Run the TorchScript SAGE model on a graph to obtain a 2-class split.
   *
   * Expects the graph's feature tensor and edge index to match the module's
   * input signature. Returns a 1D tensor of size |V| with values in {0,1}.
   *
   * @param graph Subgraph to classify.
   * @return torch::Tensor Binary labels per graph node.
   */

  torch::Tensor bisectGraph(const GNNGraph& graph);

 private:
  ClassIndexType m_n_kmeans_calls;
  SAGEType m_sage_t;
  GNNGraph m_graph;
  torch::Tensor m_feature_tensor;
  Module m_model;

  Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> m_feature_mat;
};

extern template class GNNAgglomeration<Mesh2D<double, int32_t>>;
// extern template class GNNAgglomeration<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes
#endif  // VULPES_GEOMETRY_AGGLOMERATION_GNN_AGGLOMERATION_HPP_
