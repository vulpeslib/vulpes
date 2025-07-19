#include "kmeans_agglomeration.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
MeshType KMeansAgglomeration<MeshType>::agglomerate(
    const MeshType& mesh,
    MethodType method,
    ParamType params,
    const IndVec& subset) {
  //-------------------
  // Set up
  //------------------------
  this->m_dual_map = internal::cast<ClassIndexType>(mesh.getDualMap());

  std::vector<CellType> cell_v;
  MeshIndexType n_cells = mesh.numCells();

  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }
  m_barycenters_mat.resize(dim, n_cells);

  for (size_t i = 0; i < n_cells; i++) {
    m_barycenters_mat.col(i) =
        cell_v[i].barycenter().template cast<ClassFloatType>();
  }
  //-------------------
  // Method call
  //------------------------
  auto labels = this->invokeMethod(mesh, method, params, subset);

  //-------------------
  // Result elaboration
  //------------------------
  std::vector<MeshIndexType> labels_t(labels.begin(), labels.end());
  internal::removeEmptySets(labels_t);
  return mesh.agglomerate(labels_t);
};

template <typename MeshType>
void KMeansAgglomeration<MeshType>::bisectSubGraph(
    const MeshType& mesh,
    const IndVec& subset,
    IndVec& indicator,
    ClassIndexType new_id) {
  //---------------------------
  // Extracting the sub set matrix
  //----------------------------------
  MatType extracted(m_barycenters_mat.rows(), subset.size());

  for (size_t i = 0; i < subset.size(); ++i) {
    extracted.col(i) = m_barycenters_mat.col(subset[i]);
  }

  //----------------------
  // KMeans
  //---------------------------

  std::vector<size_t> labels;
  if (m_alg_t == KMeansAlgType::Base) {
    KMeansNaive<ClassFloatType, dim> kmeans_naive(
        Eigen::Map<const Eigen::Matrix<ClassFloatType, dim, Eigen::Dynamic>>(
            extracted.data(), extracted.rows(), extracted.cols()),
        2, m_max_iter, m_tol, m_seed);
    kmeans_naive.fit();
    labels = kmeans_naive.getLabels();
  }
  if (m_alg_t == KMeansAlgType::Parallel) {
    ParallelKMeansElkan<ClassFloatType, dim> kmeans(
        extracted, 2, m_max_iter, m_tol, m_seed);
    kmeans.fit();
    labels = kmeans.getGlobalLabels();
  }

  //-----------------------
  // Updating the new cell id
  //------------------
  IndVec labels_t(labels.begin(), labels.end());
  this->groupToBisection(subset, labels_t, indicator, new_id);
}

template <typename MeshType>
typename KMeansAgglomeration<MeshType>::IndVec
KMeansAgglomeration<MeshType>::directKWay(
    const MeshType& mesh, const ClassIndexType k, const IndVec& subset) {
  MatType* mat_ptr = &m_barycenters_mat;
  MatType extracted;
  if (!subset.empty()) {
    extracted.resize(m_barycenters_mat.rows(), subset.size());

    for (size_t i = 0; i < subset.size(); ++i) {
      extracted.col(i) = m_barycenters_mat.col(subset[i]);
    }
    mat_ptr = &extracted;
  }

  std::vector<size_t> labels;

  if (m_alg_t == KMeansAlgType::Parallel) {
    ParallelKMeansElkan<ClassFloatType, dim> kmeans(
        *mat_ptr, k, m_max_iter, m_tol, m_seed);
    kmeans.fit();
    labels = kmeans.getGlobalLabels();
  }
  if (m_alg_t == KMeansAlgType::Base) {
    KMeansNaive<ClassFloatType, dim> kmeans_naive(
        Eigen::Map<const Eigen::Matrix<ClassFloatType, dim, Eigen::Dynamic>>(
            mat_ptr->data(), mat_ptr->rows(), mat_ptr->cols()),
        k, m_max_iter, m_tol, m_seed);
    kmeans_naive.fit();
    labels = kmeans_naive.getLabels();
  }
  // Conversion!!
  IndVec labels_t(labels.begin(), labels.end());

  ClassIndexType max_id = k - 1;
  IndVec cls;
  for (ClassIndexType new_cid = 0; new_cid < k; new_cid++) {
    cls = internal::extractIndexes<ClassIndexType>(labels_t, new_cid);
    this->connectedComponents(cls, labels_t, max_id);
  }

  // TODO: Fix empty new labels

  for (size_t i = 0; i < k; i++) {
    bool visited = false;
    for (size_t j = 0; j < labels_t.size(); j++) {
      if (labels_t[j] == i) {
        visited = true;
      }
    }
    if (!visited) {
      std::cerr << "KMeans empty set" << std::endl;
    }
  }

  return labels_t;
}

template class KMeansAgglomeration<Mesh2D<double, int32_t>>;
// template class KMeansAgglomeration<Mesh2D<double, int64_t>>;
}  // namespace geometry
}  // namespace vulpes
