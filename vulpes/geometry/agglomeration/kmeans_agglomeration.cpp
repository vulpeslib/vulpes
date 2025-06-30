#include "kmeans_agglomeration.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType, AlgType Alg_t>
void KMeansAgglomeration<MeshType, Alg_t>::loadMesh(const MeshType& mesh) {
  this->m_mesh = mesh;
  this->m_n_cells = mesh.numCells();
  this->m_dual_map = mesh.getDualMap();

  using CellType = Cell<
      MeshType::self_dim, typename MeshType::float_t,
      typename MeshType::index_t>;

  std::vector<CellType> cell_v;

  for (size_t i = 0; i < this->m_n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }

  m_barycenters_mat.resize(dim, this->m_n_cells);
  for (size_t i = 0; i < this->m_n_cells; i++) {
    m_barycenters_mat.col(i) = cell_v[i].barycenter();
  }
};

template <typename MeshType, AlgType Alg_t>
std::vector<typename KMeansAgglomeration<MeshType, Alg_t>::IndVec>
KMeansAgglomeration<MeshType, Alg_t>::bisectSubGraph(
    const typename KMeansAgglomeration<MeshType, Alg_t>::IndVec& subset) {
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
  if constexpr (Alg_t == AlgType::Base) {
    KMeansNaive<float_t, dim> kmeans_naive(
        Eigen::Map<const Eigen::Matrix<float_t, dim, Eigen::Dynamic>>(
            extracted.data(), extracted.rows(), extracted.cols()),
        2, m_max_iter, m_tol, m_seed);
    kmeans_naive.fit();
    labels = kmeans_naive.getLabels();
  }
  if constexpr (Alg_t == AlgType::Parallel) {
    ParallelKMeansElkan<float_t, dim> kmeans(
        extracted, 2, m_max_iter, m_tol, m_seed);
    kmeans.fit();
    labels = kmeans.getGlobalLabels();
  }

  //-----------------------
  // Creation of the comps
  //------------------

  std::vector<IndVec> classes(2);
  for (index_t i = 0; i < labels.size(); i++) {
    if (labels[i] == 0) {
      classes[0].push_back(subset[i]);
    } else {
      classes[1].push_back(subset[i]);
    }
  }

  return classes;
}

template class KMeansAgglomeration<Mesh2D<double, int32_t>, AlgType::Base>;

}  // namespace geometry
}  // namespace vulpes
