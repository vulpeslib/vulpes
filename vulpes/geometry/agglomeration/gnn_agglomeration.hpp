#ifndef VULPES_GEOMETRY_GNN_AGGLOMERATION_HPP_
#define VULPES_GEOMETRY_GNN_AGGLOMERATION_HPP_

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

// NOTE: TODO:
// I am very happy with the fact that this class works, putting together c++ and
// python is not easy. However, the code lacks clarity and re-usability in few
// aspects and a refactor is needed.
// My main concern regards the class hierarcy.
// In particular, I would like to see something more similar to MAGNET.
// A base abstract class with some common methods implementations that
// could be used also by Metis and KMeans, and then specializations.
// If a derived class is not able to implement an abstract method,
// you can just do something like
// void method() override {
//   throw std::runtime_error("Not implemented");
// }
// Concerning the class of the GNN agglomeration itself I have the following
// main comments
// - try to minimize the casting, in particular, I think an approach like the
//   one of GNNGraph is more suitable. Fix the type with which the class works
//   (float/int64) and then cast just once at the start and once at the end when
//   you actually agglomerate.
// - do not save a const reference to the mesh. an agglomeration model can work
//   on many different meshes. you do not actually need to know it in the
//   constructor. this also connects to the previous comment about fixing the
//   types used by the agglomeration model.
// - the model path to the .pt file should be passed and not hard-coded.
//   you then do run-time checks that the model loaded matches the type of
//   the class
// - in the ` VTK visulitation` step, you can use the mesh exporter class ;)
// - keep a statistic of numbers of kmeans calls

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

  GNNAgglomeration(const std::string& name, SAGEType SAGE_t);

  MeshType agglomerate(
      const MeshType& mesh,
      MethodType method_type,
      ParamType params,
      const IndVec& subset = {}) override;

 private:
  IndVec directKWay(
      const MeshType& mesh,
      const ClassIndexType k,
      const IndVec& subset = {}) override {
    throw std::runtime_error("Method does not exist");
  };

  void bisectSubGraph(
      const MeshType& mesh,
      const IndVec& subset,
      IndexTrackerType& indicator,
      ClassIndexType max_id) override;

  torch::Tensor bisectGraph(const GNNGraph& graph);

 private:
  ClassIndexType m_n_kmeans_calls;
  SAGEType m_sage_t;
  GNNGraph m_graph;
  torch::Tensor m_feature_tensor;
  torch::Tensor m_edge_index;
  Module m_model;
};

extern template class GNNAgglomeration<Mesh2D<double, int32_t>>;
// extern template class GNNAgglomeration<Mesh2D<double, int64_t>>;

}  // namespace geometry
}  // namespace vulpes
#endif  // VULPES_GEOMETRY_GNN_AGGLOMERATION_HPP_
