#include "kmeans_agglomeration.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType, AlgType Alg_t>
MeshType KMeansAgglomeration::agglomerate<MeshType, Alg_t>(
    const MeshType& mesh, MethodType method, index_t n_ref, float_t mult_type) {
  using MeshFloatType = typename MeshType::float_t;
  using MeshIndexType = typename MeshType::index_t;

  using CellType = Cell<MeshType::self_dim, MeshFloatType, MeshIndexType>;

  constexpr index_t dim = MeshType::self_dim;

  const auto& dual_map = mesh.getDualMap();

  std::vector<CellType> cell_v;
  MeshIndexType n_cells = mesh.numCells();

  for (size_t i = 0; i < n_cells; i++) {
    cell_v.emplace_back(mesh, i, CellInitBarycenter);
  }
  m_barycenters_mat.resize(dim, n_cells);

  for (size_t i = 0; i < n_cells; i++) {
    m_barycenters_mat.col(i) = cell_v[i].barycenter().cast<ClassFloatType>();
  }

  std::vector<IndVec> labels;

  switch(Alg_t){
    case "BisectNRef":
      labels = bisectNRef(mesh, dual_map);
    break;

  }


  return mesh.agglomerate(labels);
};


/*

  Se la classe KMeans non è un template non posso utlizzare 
  L'enum AlgType per selezione il tipo (base / parallel)
  Non posso decidere la dimensione a compile time

  Devo creare 4 oggetti KMeans per tutti i casi?

*/


//template<int32_t dim, AlgType Alg_t>
std::vector<KMeansAgglomeration::IndVec> KMeansAgglomeration::bisectSubGraph(
    const KMeansAgglomeration::IndVec& subset) {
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

}  // namespace geometry
}  // namespace vulpes
