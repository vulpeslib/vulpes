#include "gnn_agglomeration.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
GNNAgglomeration<MeshType>::GNNAgglomeration(
    const std::string& name, SAGEType SAGE_t) {
  //-----------------------
  // Load the SAGE m_model
  //-----------------------
  m_sage_t = SAGE_t;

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
MeshType GNNAgglomeration<MeshType>::agglomerate(
    const MeshType& mesh,
    MethodType method_type,
    ParamType params,
    const IndVec& subset) {
  m_n_kmeans_calls = 0;
  MeshIndexType n_cells = mesh.numCells();
  ClassIndexType n_features = (m_sage_t == SAGEType::Heterogeneous)
                                  ? MeshType::outer_dim + 2
                                  : MeshType::outer_dim + 1;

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

  if (m_sage_t == SAGEType::Heterogeneous) {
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
  if (m_sage_t == SAGEType::Base) {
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

  //------------------------------
  // Construct the edge_ind coo
  //------------------------------

  this->m_dual_map = internal::cast<ClassIndexType>(mesh.getDualMap());
  auto indices = this->m_dual_map.indices();
  auto values = this->m_dual_map.data();
  ClassIndexType n_edges = indices[n_cells];

  Eigen::Matrix<ClassIndexType, 2, -1, Eigen::RowMajor> edge_ind_mat(
      2, n_edges);
  // We sort the edges. Not necessary in theory
  ClassIndexType next_edge = 0;
  for (ClassIndexType i = 0; i < n_cells; i++) {
    auto size = indices[i + 1] - indices[i];
    std::vector<ClassIndexType> sec_ind_vec;

    for (ClassIndexType j = 0; j < size; j++) {
      sec_ind_vec.push_back(values[indices[i] + j]);
    }
    std::sort(sec_ind_vec.begin(), sec_ind_vec.end());
    for (ClassIndexType j = 0; j < size; j++) {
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

  m_graph = GNNGraph(m_feature_tensor, this->m_dual_map);
  //------------------------------
  // Compute new labels
  //------------------------------

  auto labels = this->invokeMethod(mesh, method_type, params, subset);

  std::vector<MeshIndexType> labels_t(labels.begin(), labels.end());
 
  MeshExporter<MeshType> exporter(mesh);
  typename MeshExporter<MeshType>::MeshDataAttachement data;
  data.cell_data["label"] = std::vector<typename MeshType::float_t>(labels.begin(), labels.end());
  exporter.setData(data);
  exporter.save("LabelledGNN.vtu");

  //------------------------------
  // agglomeration call
  //------------------------------
  return mesh.agglomerate(labels_t);
}

template <typename MeshType>
void GNNAgglomeration<MeshType>::bisectSubGraph(
    const MeshType& mesh,
    const IndVec& subset,
    IndVec& indicator,
    ClassIndexType new_id) {
  assert(!subset.empty());

  GNNGraph sub_graph = m_graph.getSubGraph(subset);
  auto classes = bisectGraph(sub_graph);

  // Check if the agglomeration failed -> fallback on kmeans
  int32_t subset_sz = subset.size();
  int32_t counter = 0;  // .index({}) ammette solo int32 e int64
  for (int32_t j = 0; j < subset_sz; j++) {
    if (classes.index({j}).template item<bool>()) {
      counter++;
    } else if (counter != 0) {
      break;
    }
  }

  bool unbalanced = (counter == subset_sz) || (counter == 0);

  if (unbalanced) {
    m_n_kmeans_calls++;

    torch::Tensor idx_cols =
        torch::arange(0, dim, torch::TensorOptions().dtype(torch::kInt64));
    torch::Tensor idx_rows =
        torch::from_blob(
            const_cast<ClassIndexType*>(subset.data()),
            {static_cast<long>(subset_sz)}, TorchMeshIndexType)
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

    for (size_t id = 0; id < labels.size(); id++) {
      if (labels[id] == 1) {
        indicator[subset[id]] = new_id;
      }
    }
  } else {
    for (int32_t id = 0; id < subset_sz; id++) {
      if (classes.index({id}).template item<bool>()) {
        indicator[subset[id]] = new_id;
      }
    }
  }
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
// template class GNNAgglomeration<Mesh2D<double, int64_t>>;
}  // namespace geometry
}  // namespace vulpes
