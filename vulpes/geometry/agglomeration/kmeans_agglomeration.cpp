#include "kmeans_agglomeration.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
MeshType KMeansAgglomeration<MeshType>::agglomerate(
    const MeshType& mesh, MethodType method, ParamType params) {
  const auto& dual_map = internal::cast<ClassIndextType>(mesh.getDualMap());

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

  auto labels = this->invokeMethod(dual_map, method, params);
  std::vector<MeshIndexType> labels_correct_t(labels.size());
  std::transform(
      labels.begin(), labels.end(), labels_correct_t.begin(),
      [](ClassIndextType elem) { return static_cast<MeshIndexType>(elem); });

  return mesh.agglomerate(labels_correct_t);
};

template <typename MeshType>
std::vector<typename KMeansAgglomeration<MeshType>::IndVec>
KMeansAgglomeration<MeshType>::bisectSubGraph(
    const KMeansAgglomeration<MeshType>::IndVec& subset) {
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

  /*
    To utilize a variant atribute we would need to split the kmeans constructor
    and the data loading phase (i think)

    Maybe it also convienient in order not to call the constructor every
    bisectGraph function call
  */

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
  // Creation of the comps
  //------------------

  std::vector<IndVec> classes(2);
  for (ClassIndextType i = 0; i < labels.size(); i++) {
    if (labels[i] == 0) {
      classes[0].push_back(subset[i]);
    } else {
      classes[1].push_back(subset[i]);
    }
  }

  return classes;
}

template <typename MeshType>
typename KMeansAgglomeration<MeshType>::IndVec
KMeansAgglomeration<MeshType>::directKWay(const ClassIndextType k) {
  std::vector<size_t> labels;

  if (m_alg_t == KMeansAlgType::Parallel) {
    ParallelKMeansElkan<ClassFloatType, dim> kmeans(
        m_barycenters_mat, k, m_max_iter, m_tol, m_seed);
    kmeans.fit();
    labels = kmeans.getGlobalLabels();
  }
  if (m_alg_t == KMeansAlgType::Base) {
    KMeansNaive<ClassFloatType, dim> kmeans_naive(
        Eigen::Map<const Eigen::Matrix<ClassFloatType, dim, Eigen::Dynamic>>(
            m_barycenters_mat.data(), m_barycenters_mat.rows(),
            m_barycenters_mat.cols()),
        k, m_max_iter, m_tol, m_seed);
    kmeans_naive.fit();
    labels = kmeans_naive.getLabels();
  }

  // Conversion of label to adequate type

  std::vector<ClassIndextType> labels_t(labels.size());

  std::transform(
      labels.begin(), labels.end(), labels_t.begin(),
      [](size_t elem) { return static_cast<ClassIndextType>(elem);});

  return labels_t;
}

template class KMeansAgglomeration<Mesh2D<double, int32_t>>;
// template class KMeansAgglomeration<Mesh2D<double, int64_t>>;
}  // namespace geometry
}  // namespace vulpes
