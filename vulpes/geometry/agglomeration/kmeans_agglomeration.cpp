

#include "kmeans_agglomeration.hpp"

#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/utils/vvutils.hpp"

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
  const auto labels = this->invokeMethod(mesh, method, params, subset);

  //-------------------
  // Result elaboration
  //------------------------
  std::vector<MeshIndexType> labels_t(labels.begin(), labels.end());
  internal::removeEmptySets(labels_t);

  // TODO: remove
  MeshExporter exporter(mesh);
  typename decltype(exporter)::MeshDataAttachement data;
  for (int i = 0; i < mesh.numCells(); ++i) {
    data.cell_data["agg"].push_back(labels_t[i]);
  }
  exporter.setData(data);
  exporter.save("agglomerate.tmp.vtu");

  std::exit(-1);

  return mesh.agglomerate(labels_t);
};

template <typename MeshType>
void KMeansAgglomeration<MeshType>::bisectSubGraph(
    const MeshType& mesh,
    const IndVec& subset,
    IndexTrackerType& indicator,
    ClassIndexType new_id) {
  const auto labels = directKWay(mesh, 2, subset);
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

  std::cout << labels << std::endl;
  IndexTrackerType indicator(labels);
  ClassIndexType max_id = k - 1;
  for (ClassIndexType new_cid = 0; new_cid < k; new_cid++) {
    const auto cls = indicator.indicesOf(new_cid);
    this->connectedComponents(cls, indicator, max_id);
  }
  internal::checkEmptySets(indicator.getValues());
  return indicator.getValues();
}

template class KMeansAgglomeration<Mesh2D<double, int32_t>>;
// template class KMeansAgglomeration<Mesh2D<double, int64_t>>;
}  // namespace geometry
}  // namespace vulpes
