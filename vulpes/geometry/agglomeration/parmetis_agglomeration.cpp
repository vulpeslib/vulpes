#include "vulpes/geometry/agglomeration/parmetis_agglomeration.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
typename ParmetisAgglomeration<MeshType>::IndVec
ParmetisAgglomeration<MeshType>::directKWay(
    const MeshType& mesh, const ClassIndexType k, const IndVec& subset) {
  const auto rank = mpi::rank();
  const auto size = mpi::size();

  /*
  I dont understand why i have to redeclare the alias of these types
  */
  using ClassIndexType = typename ParmetisAgglomeration<MeshType>::index_t;
  using index_t = int32_t;  // This is the type parmetis expects

  MapType* dual_map = &this->m_dual_map;
  MapType sub_dual_map;
  if (!subset.empty()) {
    sub_dual_map = vulpes::geometry::internal::buildSubDual<ClassIndexType>(
        this->m_dual_map, subset);
    dual_map = &sub_dual_map;
  }

  index_t nparts = k;
  // how many vertices on each proc
  std::vector<index_t> vtxdist(size + 1);
  // crs map in Metis format
  std::vector<index_t> xadj;
  std::vector<index_t> adjncy;

  if (rank == 0) {
    // how many vertices on each proc
    vtxdist[0] = 0;
    for (int i = 0; i < size; ++i) {
      vtxdist[i + 1] = vtxdist[i] + dual_map->size() / size +
                       (i < (dual_map->size() % size));
    }
    assert(vtxdist.back() == dual_map->size());

    // build local crs map for others
    for (int p = 1; p < size; ++p) {
      xadj.resize(vtxdist[p + 1] - vtxdist[p] + 1);
      const std::size_t adjncy_size =
          dual_map->indices()[vtxdist[p + 1]] - dual_map->indices()[vtxdist[p]];
      const auto offset = dual_map->indices()[vtxdist[p]];
      for (std::size_t j = 0; j < xadj.size(); ++j) {
        xadj[j] = dual_map->indices()[j + vtxdist[p]] - offset;
      }
      mpi::send(xadj, p);
      mpi::send(adjncy_size, p);
      mpi::send(&dual_map->data()[offset], adjncy_size, p);
    }

    // build local crs map for self
    xadj.assign(
        dual_map->indices().begin(),
        dual_map->indices().begin() + vtxdist[1] + 1);
    adjncy.assign(
        dual_map->data().begin(),
        dual_map->data().begin() + dual_map->indices()[vtxdist[1]]);
  } else {
    mpi::recv(xadj, 0);
    adjncy.resize(mpi::recv<std::size_t>(0));
    mpi::recv(adjncy.data(), static_cast<int32_t>(adjncy.size()), 0);
  }
  mpi::bcast(vtxdist, 0);

  // ParMETIS parameters
  index_t ncon = 1;
  index_t wgtflag = 0;
  index_t numflag = 0;
  real_t ubvec = 1.05;
  const index_t random_seed = 0;
  index_t options[3] = {1, 0, random_seed};
  assert(ncon == 1);
  std::vector<real_t> tpwgts(ncon * k);
  for (int i = 0; i < k; ++i) {
    tpwgts[i] = 1. / static_cast<double>(k);
  }

  // result buffer
  std::vector<index_t> part(vtxdist[rank + 1] - vtxdist[rank]);

  // Partition the graph
  auto comm = MPI_COMM_WORLD;
  index_t edgecut;
  ParMETIS_V3_PartKway(
      vtxdist.data(), xadj.data(), adjncy.data(), nullptr, nullptr, &wgtflag,
      &numflag, &ncon, &nparts, tpwgts.data(), &ubvec, options, &edgecut,
      part.data(), &comm);

  std::vector<ClassIndexType> labels_t(part.begin(), part.end());
  if (m_compute_connected) {
    ClassIndexType max_id = k - 1;
    IndVec cls;
    for (ClassIndexType new_cid = 0; new_cid < k; new_cid++) {
      // Attention: with another implementation can lead to mistakes
      cls = internal::extractIndexes<ClassIndexType>(labels_t, new_cid);
      this->connectedComponents(cls, labels_t, max_id);
    }
  }

  for (size_t i = 0; i < k; i++) {
    bool visited = false;
    for (size_t j = 0; j < labels_t.size(); j++) {
      if (labels_t[j] == i) {
        visited = true;
      }
    }
    if (!visited) {
      std::cerr << "Parmetis empty set" << std::endl;
    }
  }

  return labels_t;
}

template <typename MeshType>
void ParmetisAgglomeration<MeshType>::bisectSubGraph(
    const MeshType& mesh,
    const IndVec& subset,
    IndVec& indicator,
    ClassIndexType new_id) {
  auto labels = directKWay(mesh, 2, subset);
  this->groupToBisection(subset, labels, indicator, new_id);
}

template <typename MeshType>
MeshType ParmetisAgglomeration<MeshType>::agglomerate(
    const MeshType& mesh,
    MethodType method_type,
    ParamType params,
    const IndVec& subset) {
  //-------------------
  // Set up
  //------------------------
  if (method_type == DirectKWay) {
    m_compute_connected = true;
  }
  this->m_dual_map = internal::cast<ClassIndexType>(mesh.getDualMap());

  //-------------------
  // Method call
  //------------------------
  auto labels = this->invokeMethod(mesh, method_type, params, subset);

  MeshExporter<MeshType> exporter(mesh);
  typename MeshExporter<MeshType>::MeshDataAttachement data;
  data.cell_data["label"] =
      std::vector<typename MeshType::float_t>(labels.begin(), labels.end());
  exporter.setData(data);
  exporter.save("LabelledParmetis.vtu");

  //-------------------
  // Result elaboration
  //------------------------
  std::vector<MeshIndexType> labels_t(labels.begin(), labels.end());
  internal::removeEmptySets(labels_t);
  return mesh.agglomerate(labels_t);
}

template class ParmetisAgglomeration<Mesh2D<double, int32_t>>;
// template class ParmetisAgglomeration<Mesh2D<double, int64_t>>;
}  // namespace geometry
}  // namespace vulpes
