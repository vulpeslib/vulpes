// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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

#include "vulpes/geometry/agglomeration/gnn_agglomeration.hpp"

#include <iostream>
#include <string>
#include <vector>

#include "vulpes/utils/eigen.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
GNNAgglomeration<MeshType>::GNNAgglomeration(
    const std::string& name, SAGEType SAGE_t) {
  m_sage_t = SAGE_t;
  // Load the SAGE m_model
  if (name.ends_with(".pt")) {
    m_model = torch::jit::load(name);
  } else {
    std::string model_file;
    if (MeshType::self_dim == 2) {
      switch (SAGE_t) {
        case SAGEType::Base:
          model_file = name + "SAGEbase2D.pt";
          break;
        case SAGEType::Heterogeneous:
          model_file = name + "SAGEhetero2D.pt";
          break;
      }
    } else if (MeshType::self_dim == 3) {
      switch (SAGE_t) {
        case SAGEType::Base:
          model_file = name + "SAGEbase3D.pt";
          break;
        case SAGEType::Heterogeneous:
          model_file = name + "SAGEhetero3D.pt";
          break;
      }
    }
    m_model = torch::jit::load(model_file);
  }
};

template <typename MeshType>
std::vector<MeshType> GNNAgglomeration<MeshType>::agglomerate(
    const MeshType& mesh,
    MethodType method_type,
    ParamType params,
    bool return_hierarchy,
    const std::string& segregated_tag,
    const IndVec& subset) {
  m_n_kmeans_calls = 0;
  const auto n_cells = static_cast<std::size_t>(mesh.numCells());
  const std::size_t het_features = (m_sage_t == SAGEType::Heterogeneous);
  const auto n_features = MeshType::self_dim + 1 + het_features;

  std::vector<Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>> cell_v;
  cell_v.reserve(n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }

  //---------------------------------
  // Construct the feature tensor
  //---------------------------------
  // First we stack all the centroids vectors and measures in separate tensors
  m_feature_mat.resize(n_cells, n_features);

  if (m_sage_t == SAGEType::Heterogeneous) {
    const auto& cells_tags = mesh.getMeshTags().tags[MeshType::self_dim];
    const auto& mat_prop_vec = cells_tags.at(segregated_tag);
    for (size_t i = 0; i < n_cells; i++) {
      m_feature_mat(i, n_features - 1) = mat_prop_vec[i];
    }
  }

  for (size_t i = 0; i < n_cells; i++) {
    m_feature_mat.row(i).head(MeshType::self_dim) = cell_v[i].barycenter();
    m_feature_mat(i, MeshType::self_dim) = cell_v[i].measure();
  }

  m_feature_tensor =
      torch::from_blob(
          m_feature_mat.data(), {m_feature_mat.rows(), m_feature_mat.cols()},
          torch::TensorOptions().dtype(s_torch_mesh_float_type))
          .clone();

  if constexpr (s_torch_mesh_float_type != torch::kFloat32) {
    m_feature_tensor = m_feature_tensor.to(torch::kFloat32);
  }

  //------------------------------
  // build the graph (edge tensor)
  this->m_dual_map = internal::cast<ClassIndexType>(mesh.getDualMap());
  m_graph = GNNGraph(m_feature_tensor, this->m_dual_map);

  //------------------------------
  // agglomerate
  Profiler::start("agg::invokeMethod");
  const auto labels_hierarchy =
      this->invokeMethod(mesh, method_type, params, segregated_tag, subset);
  Profiler::stop("agg::invokeMethod");
  std::vector<MeshType> meshes;
  const auto start_label = return_hierarchy ? 0 : labels_hierarchy.size() - 1;
  for (std::size_t i = start_label; i < labels_hierarchy.size(); ++i) {
    const std::vector<MeshIndexType> labels_t(
        labels_hierarchy[i].begin(), labels_hierarchy[i].end());
    meshes.push_back(mesh.agglomerate(labels_t));
  }
  return meshes;
}

template <typename MeshType>
typename GNNAgglomeration<MeshType>::IndVec
GNNAgglomeration<MeshType>::bisectSubGraph(
    const MeshType&, const IndVec& subset) {
  assert(!subset.empty());

  const GNNGraph sub_graph = m_graph.getSubGraph(subset);
  const auto classes = bisectGraph(sub_graph).to(torch::kInt32);

  // Check if the agglomeration produced only one class
  const auto sum = classes.sum().template item<int32_t>();
  const auto unbalanced = (sum == 0) || (sum == classes.numel());

  if (!unbalanced) {
    assert(static_cast<std::size_t>(classes.numel()) == subset.size());
    IndVec labels(subset.size());
    const auto* ptr = classes.template data_ptr<int32_t>();
    for (size_t i = 0; i < labels.size(); ++i) {
      labels[i] = ptr[i];
    }
    return labels;
  }

  m_n_kmeans_calls++;
  std::cout << "Kmeans number: " << m_n_kmeans_calls << std::endl;

  using BarycenterType = Eigen::Matrix<MeshFloatType, dim, Eigen::Dynamic>;
  BarycenterType barycenters =
      m_feature_mat(subset, Eigen::seqN(0, Eigen::fix<dim>)).transpose();
  KMeansNaive<MeshFloatType, dim> kmeans(
      EigenVulpes::toConstMap(barycenters), 2, 10e6);

  kmeans.fit();
  const auto labels = kmeans.getLabels();
  return {labels.begin(), labels.end()};
};

template <typename MeshType>
torch::Tensor GNNAgglomeration<MeshType>::bisectGraph(const GNNGraph& graph) {
  // NOTE: be carefull with name notation, you are shadowing a variable
  const auto& X = graph.getFeatureTensor();
  const auto& edge_ind = graph.getEdgeIndexTensor();
  auto res = m_model.forward({X, edge_ind}).toTensor();
  return res.index({"...", 0}) > 0.5;
};

template class GNNAgglomeration<Mesh2D<double, int32_t>>;
template class GNNAgglomeration<Mesh3D<double, int32_t>>;

}  // namespace geometry
}  // namespace vulpes
