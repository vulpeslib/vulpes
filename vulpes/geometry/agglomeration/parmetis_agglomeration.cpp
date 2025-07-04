#include "vulpes/geometry/agglomeration/parmetis_agglomeration.hpp"

namespace vulpes {
namespace geometry {

template <typename MeshType>
typename ParmetisAgglomeration<MeshType>::IndVec
ParmetisAgglomeration<MeshType>::directKWay(const MeshType& mesh,
    const typename ParmetisAgglomeration<MeshType>::ClassIndexType k) {
  const auto rank = mpi::rank();
  const auto size = mpi::size();

  /*
  I dont understand why i have to redeclare the alias of these types 
  */
  using ClassIndexType = typename ParmetisAgglomeration<MeshType>::index_t;
  using index_t = int32_t;  // This is the type parmetis expects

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
      vtxdist[i + 1] =
          vtxdist[i] + this->m_dual_map.size() / size + (i < (this->m_dual_map.size() % size));
    }
    assert(vtxdist.back() == this->m_dual_map.size());

    // build local crs map for others
    for (int p = 1; p < size; ++p) {
      xadj.resize(vtxdist[p + 1] - vtxdist[p] + 1);
      const std::size_t adjncy_size =
          this->m_dual_map.indices()[vtxdist[p + 1]] - this->m_dual_map.indices()[vtxdist[p]];
      const auto offset = this->m_dual_map.indices()[vtxdist[p]];
      for (std::size_t j = 0; j < xadj.size(); ++j) {
        xadj[j] = this->m_dual_map.indices()[j + vtxdist[p]] - offset;
      }
      mpi::send(xadj, p);
      mpi::send(adjncy_size, p);
      mpi::send(&this->m_dual_map.data()[offset], adjncy_size, p);
    }

    // build local crs map for self
    xadj.assign(
        this->m_dual_map.indices().begin(), this->m_dual_map.indices().begin() + vtxdist[1] + 1);
    adjncy.assign(
        this->m_dual_map.data().begin(), this->m_dual_map.data().begin() + this->m_dual_map.indices()[vtxdist[1]]);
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
  return labels_t;
}
template <typename MeshType>
MeshType ParmetisAgglomeration<MeshType>::agglomerate(
    const MeshType& mesh, MethodType method_type, ParamType params) {
  this->m_dual_map = internal::cast<ClassIndexType>(mesh.getDualMap());
  auto labels = this->invokeMethod(mesh, method_type, params);

  std::vector<MeshIndexType> labels_t(labels.begin(), labels.end());
  return mesh.agglomerate(labels_t);
}

template class ParmetisAgglomeration<Mesh2D<double, int32_t>>;
// template class ParmetisAgglomeration<Mesh2D<double, int64_t>>;
}  // namespace geometry
}  // namespace vulpes
