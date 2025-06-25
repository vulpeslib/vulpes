#ifndef VULPES_GEOMETRY_GNN_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_GNN_AGGLOMERATION_HPP_

#include <torch/script.h>
#include <torch/torch.h>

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
#include "vulpes/geometry/cell.hpp"
#include "vulpes/geometry/gnn_graph.hpp"
#include "vulpes/geometry/kmeans.hpp"
#include "vulpes/geometry/mesh.hpp"

namespace vulpes {
namespace geometry {

enum class SAGEType { Base = 0, Heterogeneous };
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
template <typename MeshType, SAGEType SAGE_t>
class GNNAgglomeration {
 public:
  using Module = torch::jit::script::Module;
  using float_t = MeshType::float_t;
  using index_t = MeshType::index_t;
  using IndVec = std::vector<index_t>;

  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  static constexpr torch::ScalarType TorchMeshFloatType = MeshToTorchFloat<MeshFloatType>::type;
  static constexpr torch::ScalarType TorchMeshIndexType = MeshToTorchIndex<MeshIndexType>::type;

  constexpr static index_t dim = MeshType::outer_dim;

  GNNAgglomeration(const MeshType& mesh, const std::string& models_dir);

  MeshType bisectNRef(const index_t n_ref, std::vector<IndVec> subset = {});
  // MeshType bisectMultFact(const double mult_fact);

 private:
  std::vector<IndVec> bisectNRefRecursive(index_t n_ref, IndVec subset);
  std::vector<IndVec> bisectSubgraph(IndVec subset);
  torch::Tensor bisectGraph(const GNNGraph& graph);

 private:
  index_t m_n_nodes;
  const MeshType& m_mesh;
  GNNGraph m_graph;
  torch::Tensor m_feature_tensor;
  torch::Tensor m_edge_index;
  Module m_model;
};

extern template class GNNAgglomeration<Mesh2D<double, int32_t>, SAGEType::Base>;
extern template class GNNAgglomeration<
    Mesh2D<double, int32_t>,
    SAGEType::Heterogeneous>;

}  // namespace geometry
}  // namespace vulpes
#endif  // VULPES_GEOMETRY_GNN_AGGLOMERATION_HPP_
