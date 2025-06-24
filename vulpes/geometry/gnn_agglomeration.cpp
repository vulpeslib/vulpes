#include "gnn_agglomeration.hpp"

#include <iostream>

namespace vulpes {
namespace geometry {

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
GNNAgglomeration<MeshType, SAGE_t>::GNNAgglomeration(
    const MeshType& mesh, const std::string& models_dir)
    : m_mesh(mesh) {
  using MeshFloatType = MeshType::float_t;
  using MeshIndexType = MeshType::index_t;

  auto TorchMeshFloatType = MeshToTorchFloat<MeshFloatType>::type;
  auto TorchMeshIndexType = MeshToTorchIndex<MeshIndexType>::type;

  MeshIndexType n_cells = mesh.numCells();
  constexpr index_t n_features = (SAGE_t == SAGEType::Heterogeneous)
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
  std::cout << "Constructing feature tensor" << std::endl;

  Eigen::Matrix<MeshFloatType, -1, -1, Eigen::RowMajor> feature_mat(
      n_features, n_cells);

  if constexpr (SAGE_t == SAGEType::Heterogeneous) {
    const auto& cells_tags = mesh.getMeshTags().tags[MeshType::self_dim];
    std::cout << cells_tags.size() << std::endl;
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

  m_graph = GNNGraph(m_feature_tensor, m_edge_index);

  //-----------------------
  // Load the SAGE m_model
  //-----------------------

  std::string model_file;

  if constexpr (MeshType::self_dim == 2) {
    switch (SAGE_t) {
      case SAGEType::Base:
        model_file = models_dir + "SAGEbase2D.pt";
      case SAGEType::Heterogeneous:
        model_file = models_dir + "SAGEhetero2D.pt";
        break;
    }
  } else if constexpr (MeshType::self_dim == 3) {
    switch (SAGE_t) {
      case SAGEType::Base:
        model_file = models_dir + "SAGEbase3D.pt";
      case SAGEType::Heterogeneous:
        model_file = models_dir + "SAGEhetero3D.pt";
        break;
    }
  }
  m_model = torch::jit::load(model_file);
}

template <typename MeshType, SAGEType SAGE_t>
MeshType GNNAgglomeration<MeshType, SAGE_t>::bisectNRef(
    const index_t n_ref, std::vector<IndVec> subset) {
  //------------------------------------
  // New label computation
  //----------------------------------

  assert(n_ref > 0);

  if (subset.empty()) {
    std::vector<index_t> all_inds(m_n_nodes);
    for (index_t i = 0; i < m_n_nodes; i++) {
      all_inds[i] = i;
    }
    subset.push_back(all_inds);
  }

  std::vector<IndVec> new_classes;
  for (auto& part : subset) {
    auto part_new_classes = bisectNRefRecursive(n_ref, part);
    new_classes.insert(
        new_classes.end(), part_new_classes.begin(), part_new_classes.end());
  }

  //---------------------------
  // Agglomeration step
  //------------------------------

  // If one or more subsets is specified the bisection process is applied only
  // on those elements The remaining one from the mess will be left unchanged
  // The final label vector will be agglomerated labels + unchaged labels

  std::vector<index_t> old_to_new_cell(m_n_nodes);
  std::set<index_t> used_indices;
  index_t new_label = 0;

  for (index_t i = 0; i < new_classes.size(); i++) {
    for (index_t j = 0; j < new_classes[i].size(); j++) {
      old_to_new_cell[new_classes[i][j]] = new_label;
      used_indices.insert(new_classes[i][j]);
    }
    new_label++;
  }
  std::set<index_t> all_indices;
  for (index_t i = 0; i < m_n_nodes; i++) {
    all_indices.insert(i);
  }

  std::vector<index_t> unused_indices;
  std::set_difference(
      all_indices.begin(), all_indices.end(), used_indices.begin(),
      used_indices.end(), std::back_inserter(unused_indices));

  for (auto elem : unused_indices) {
    old_to_new_cell[elem] = new_label;
    new_label++;
  }

  //------------------------
  // VTK visulitation
  //------------------------

  auto labels = old_to_new_cell;

  auto n_cells = m_mesh.numCells();
  vtkNew<vtkUnstructuredGrid> vtk_unstructured_grid;
  vtkNew<vtkPoints> points;

  for (const auto& point : m_mesh.getVertexes()) {
    points->InsertNextPoint(point[0], point[1], 0.0);
  }
  vtk_unstructured_grid->SetPoints(points);

  vtkNew<vtkCellArray> cells;
  for (int cell_id = 0; cell_id < m_mesh.numCells(); ++cell_id) {
    const auto cell = m_mesh.getCellToVtxMap().getRow(cell_id);
    std::vector<vtkIdType> vtk_ids(cell.size());
    for (int i = 0; i < cell.size(); ++i) {
      vtk_ids[i] = static_cast<vtkIdType>(cell[i]);
    }

    cells->InsertNextCell(vtk_ids.size(), vtk_ids.data());
  }
  vtk_unstructured_grid->SetCells(VTK_POLYGON, cells);

  // Cluster IDs (cell data)
  vtkNew<vtkIntArray> cluster_labels;
  cluster_labels->SetName("ClusterID");
  cluster_labels->SetNumberOfComponents(1);
  cluster_labels->SetNumberOfTuples(n_cells);

  // Explicitly cast size_t labels to int for VTK
  for (vtkIdType i = 0; i < static_cast<vtkIdType>(n_cells); ++i) {
    cluster_labels->SetValue(i, static_cast<int>(labels[i]));
  }

  vtk_unstructured_grid->GetCellData()->AddArray(cluster_labels);
  vtk_unstructured_grid->GetCellData()->SetScalars(cluster_labels);

  // Print some information about the vtk mesh
  auto cellData = vtk_unstructured_grid->GetCellData();
  // std::cout << "CellData arrays in the mesh:" << std::endl;
  for (int i = 0; i < cellData->GetNumberOfArrays(); ++i) {
    // std::cout << " - " << cellData->GetArrayName(i) << std::endl;
  }

  // Save mesh in .vtu file
  vtkNew<vtkXMLUnstructuredGridWriter> writer;
  writer->SetFileName("LabelledOriginalMesh.vtu");
  writer->SetInputData(vtk_unstructured_grid);
  writer->Write();

  //-----------------------------------------

  return m_mesh.agglomerate(old_to_new_cell);
};

// Bisect recursive

template <typename MeshType, SAGEType SAGE_t>
std::vector<typename GNNAgglomeration<MeshType, SAGE_t>::IndVec>
GNNAgglomeration<MeshType, SAGE_t>::bisectNRefRecursive(
    index_t n_ref, IndVec subset) {
  //----------------------------------
  // Recursive step
  //---------------------------------------

  if (n_ref > 0 && subset.size() > 1) {
    std::vector<IndVec> dichotomy_classes = bisectSubgraph(subset);

    auto first_half_classes =
        bisectNRefRecursive(n_ref - 1, dichotomy_classes[0]);
    auto second_half_classes =
        bisectNRefRecursive(n_ref - 1, dichotomy_classes[1]);

    std::vector<IndVec> result(first_half_classes);

    result.insert(
        result.end(), second_half_classes.begin(), second_half_classes.end());
    return result;
  }

  //--------------------
  // Base case
  //---------------------

  // GNN expects int64_t we need to convert types

  if constexpr (!std::is_same_v<index_t, int64_t>) {
    std::vector<int64_t> int64_subset(subset.size());
    for (index_t i = 0; i < subset.size(); i++) {
      int64_subset[i] = static_cast<int64_t>(subset[i]);
    }

    auto int64_conect_comps = m_graph.connectedComponents(int64_subset);

    std::vector<IndVec> mesh_index_type_connected_comps;
    mesh_index_type_connected_comps.reserve(int64_conect_comps.size());
    for (const auto& comp : int64_conect_comps) {
      IndVec converted;
      converted.reserve(comp.size());
      for (auto v : comp) {
        converted.push_back(static_cast<index_t>(v));
      }
      mesh_index_type_connected_comps.push_back(std::move(converted));
    }

    return mesh_index_type_connected_comps;

  } else {
    return m_graph.connectedComponents(subset);
  }
};

template <typename MeshType, SAGEType SAGE_t>
std::vector<typename GNNAgglomeration<MeshType, SAGE_t>::IndVec>
GNNAgglomeration<MeshType, SAGE_t>::bisectSubgraph(IndVec subset) {
  if (subset.size() <= 0) {
    return {};
  }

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
    std::cout << "KMeans" << std::endl;
    class_0_indices.clear();
    class_1_indices.clear();

    torch::Tensor indices =
        torch::arange(0, dim, torch::TensorOptions().dtype(torch::kInt64));
    auto barycenter_tens =
        m_feature_tensor.index({torch::indexing::Slice(), indices});

    // KMeans expects a Dim * N_Sample with col major layout
    // We have N_sample * dim tensor with row major layout
    // They have the same disposition in memory

    barycenter_tens.contiguous();
    // PROBLEMI: Queste linee restituiscono tutti punti identici
    KMeansNaive<float, dim> kmeans(
        Eigen::Map<const Eigen::Matrix<float, dim, Eigen::Dynamic>>(
            barycenter_tens.data_ptr<float>(), dim, barycenter_tens.size(0)),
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
    const GNNGraph& m_graph) {
  const auto& [X, edge_ind] = m_graph.getData();
  auto res = m_model.forward({X, edge_ind}).toTensor();
  return res.index({"...", 0}) > 0.5;
};

template class GNNAgglomeration<Mesh2D<double, int32_t>, SAGEType::Base>;
template class GNNAgglomeration<
    Mesh2D<double, int32_t>,
    SAGEType::Heterogeneous>;
}  // namespace geometry
}  // namespace vulpes
