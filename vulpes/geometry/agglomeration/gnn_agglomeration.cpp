#include "gnn_agglomeration.hpp"

#include <iostream>

namespace vulpes {
namespace geometry {

template <typename MeshType, SAGEType SAGE_t>
GNNAgglomeration<MeshType, SAGE_t>::GNNAgglomeration(
    const std::string& models_dir) {
  //-----------------------
  // Load the SAGE m_model
  //-----------------------

  std::string model_file;

  if constexpr (MeshType::self_dim == 2) {
    switch (SAGE_t) {
      case SAGEType::Base:
        model_file = models_dir + "SAGEbase2D.pt";
        break;
      case SAGEType::Heterogeneous:
        model_file = models_dir + "SAGEhetero2D.pt";
        break;
    }
  } else if constexpr (MeshType::self_dim == 3) {
    switch (SAGE_t) {
      case SAGEType::Base:
        model_file = models_dir + "SAGEbase3D.pt";
        break;
      case SAGEType::Heterogeneous:
        model_file = models_dir + "SAGEhetero3D.pt";
        break;
    }
  }
  m_model = torch::jit::load(model_file);
}

template <typename MeshType, SAGEType SAGE_t>
void GNNAgglomeration<MeshType, SAGE_t>::loadMesh(const MeshType& mesh) {
  MeshIndexType n_cells = mesh.numCells();
  constexpr index_t n_features = (SAGE_t == SAGEType::Heterogeneous)
                                     ? MeshType::outer_dim + 2
                                     : MeshType::outer_dim + 1;


  this->m_mesh = mesh;
  this->m_n_cells = mesh.numCells();
  this->m_dual_map = mesh.getDualMap();
  std::vector<Cell2D<MeshFloatType, MeshIndexType>> cell_v;
  cell_v.reserve(n_cells);
  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }

  //---------------------------------
  // Construct the feature tensor
  //---------------------------------
  // First we stack all the centroids vectors and measures in separate tensors

  Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> feature_mat(
      n_features, n_cells);

  if constexpr (SAGE_t == SAGEType::Heterogeneous) {
    const auto& cells_tags = mesh.getMeshTags().tags[MeshType::self_dim];
    assert(cells_tags.size() == 1);
    auto it = cells_tags.begin();

    std::string tag_name = it->first;
    const auto& mat_prop_vec = it->second;

    Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> barycenter_mat(
        MeshType::outer_dim, n_cells);
    Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> measure_mat(
        1, n_cells);
    Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> material_property_mat(
        1, n_cells);

    for (size_t i = 0; i < n_cells; i++) {
      barycenter_mat.col(i) = cell_v[i].barycenter();
      measure_mat(0, i) = cell_v[i].measure();
      material_property_mat(0, i) = mat_prop_vec[i];
    }

    feature_mat.topRows(MeshType::outer_dim) = barycenter_mat;
    feature_mat.row(n_features - 2) = measure_mat;
    feature_mat.bottomRows(1) = material_property_mat;
    feature_mat.transposeInPlace();
  }
  if constexpr (SAGE_t == SAGEType::Base) {
    Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> barycenter_mat(
        MeshType::outer_dim, n_cells);
    Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> measure_mat(
        1, n_cells);

    for (size_t i = 0; i < n_cells; i++) {
      barycenter_mat.col(i) = cell_v[i].barycenter();
      measure_mat(0, i) = cell_v[i].measure();
    }
    feature_mat.topRows(MeshType::outer_dim) = barycenter_mat;
    feature_mat.bottomRows(1) = measure_mat;
    feature_mat.transposeInPlace();
  }
  m_feature_tensor =
      torch::from_blob(
          feature_mat.data(), {feature_mat.rows(), feature_mat.cols()},
          torch::TensorOptions().dtype(TorchMeshFloatType))
          .clone();

  if (TorchMeshFloatType != torch::kFloat32) {
    m_feature_tensor = m_feature_tensor.to(torch::kFloat32);
  }
  m_n_nodes = m_feature_tensor.size(0);

  //------------------------------
  // Construct the edge_ind coo
  //------------------------------

  auto dual_graph = mesh.getDualMap();
  auto indices = dual_graph.indices();
  auto values = dual_graph.data();
  index_t n_edges = indices[n_cells];

  Eigen::Matrix<index_t, 2, -1, Eigen::RowMajor> edge_ind_mat(2, n_edges);
  // We sort the edges. Not necessary in theory
  index_t next_edge = 0;
  for (index_t i = 0; i < n_cells; i++) {
    auto size = indices[i + 1] - indices[i];
    std::vector<index_t> sec_ind_vec;

    for (index_t j = 0; j < size; j++) {
      sec_ind_vec.push_back(values[indices[i] + j]);
    }
    std::sort(sec_ind_vec.begin(), sec_ind_vec.end());
    for (index_t j = 0; j < size; j++) {
      edge_ind_mat(0, next_edge) = i;
      edge_ind_mat(1, next_edge) = sec_ind_vec[j];
      next_edge++;
    }
  }

  m_edge_index =
      torch::from_blob(
          edge_ind_mat.data(), {edge_ind_mat.rows(), edge_ind_mat.cols()},
          torch::TensorOptions().dtype(TorchMeshIndexType))
          .clone();

  if (TorchMeshIndexType != torch::kInt64) {
    m_edge_index = m_edge_index.to(torch::kInt64);
  }

  m_graph = GNNGraph(m_feature_tensor, mesh.getDualMap());
}

template <typename MeshType, SAGEType SAGE_t>
std::vector<typename GNNAgglomeration<MeshType, SAGE_t>::IndVec>
GNNAgglomeration<MeshType, SAGE_t>::bisectSubGraph(IndVec& subset) {
  if (subset.size() <= 0) {
    return {};
  }

  // Print subset values before graph creation
  std::cout << "[bisectSubGraph] subset values: ";
  for (const auto& val : subset) {
    std::cout << val << " ";
  }
  std::cout << std::endl;

  GNNGraph sub_graph;

  if constexpr (!std::is_same_v<index_t, int64_t>) {
    std::vector<int64_t> int64_subset(subset.size());
    for (index_t i = 0; i < subset.size(); i++) {
      int64_subset[i] = static_cast<int64_t>(subset[i]);
    }
    sub_graph = m_graph.getSubGraph(int64_subset);
  } else {
    sub_graph = m_graph.getSubGraph(subset);
  }

  auto classes = bisectGraph(sub_graph);

  std::vector<index_t> class_0_indices;
  std::vector<index_t> class_1_indices;

  for (index_t j = 0; j < subset.size(); j++) {
    if (classes.index({j}).template item<bool>()) {
      class_0_indices.push_back(subset[j]);
    } else {
      class_1_indices.push_back(subset[j]);
    }
  }

  // Check if the agglomeration failed -> fallback on kmeans
  if (class_0_indices.size() == 0 || class_1_indices.size() == 0) {
    class_0_indices.clear();
    class_1_indices.clear();

    torch::Tensor idx_cols =
        torch::arange(0, dim, torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor idx_rows =
        torch::from_blob(
            subset.data(), {static_cast<long>(subset.size())},
            TorchMeshIndexType)
            .clone();

    idx_rows = idx_rows.to(torch::kInt64);

    auto selected_rows =
        m_feature_tensor.index({idx_rows, at::indexing::Slice()}).clone();
    auto barycenters =
        selected_rows.index({at::indexing::Slice(), idx_cols}).clone();

    barycenters = barycenters.contiguous();
    /*
          barycenters is a row major N_sample * dim tensor
          KMeans expects a column major matrix  dim * N_samples matrix

          They have the same memory layout. I dont know if its a reliable thing.

    */
    KMeansNaive<float, dim> kmeans(
        Eigen::Map<const Eigen::Matrix<float, dim, Eigen::Dynamic>>(
            barycenters.template data_ptr<float>(), barycenters.size(1),
            barycenters.size(0)),
        2, 10e6);

    kmeans.fit();
    auto labels = kmeans.getLabels();

    for (index_t i = 0; i < labels.size(); i++) {
      if (labels[i] == 0) {
        class_0_indices.push_back(subset[i]);
      } else {
        class_1_indices.push_back(subset[i]);
      }
    };
  };
  return {class_0_indices, class_1_indices};
};

template <typename MeshType, SAGEType SAGE_t>
torch::Tensor GNNAgglomeration<MeshType, SAGE_t>::bisectGraph(
    const GNNGraph& graph) {
  // NOTE: be carefull with name notation, you are shadowing a variable
  const auto& X = graph.getFeatureTensor();
  const auto& edge_ind = graph.getEdgeIndexTensor();

  std::cout << "[bisectGraph] X shape: " << X.sizes() << std::endl;
  std::cout << "[bisectGraph] X dtype: " << X.dtype() << std::endl;
  std::cout << "[bisectGraph] X (first row): ";
  if (X.size(0) > 0) std::cout << X << std::endl;

  std::cout << "[bisectGraph] edge_ind shape: " << edge_ind.sizes() << std::endl;
  std::cout << "[bisectGraph] edge_ind dtype: " << edge_ind.dtype() << std::endl;
  std::cout << "[bisectGraph] edge_ind (first column): ";
  if (edge_ind.size(1) > 0) std::cout << edge_ind << std::endl;

  auto res = m_model.forward({X, edge_ind}).toTensor();
  return res.index({"...", 0}) > 0.5;
};

template class GNNAgglomeration<Mesh2D<double, int32_t>, SAGEType::Base>;
template class GNNAgglomeration<
    Mesh2D<double, int32_t>,
    SAGEType::Heterogeneous>;
}  // namespace geometry
}  // namespace vulpes
