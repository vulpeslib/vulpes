// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
// This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify
// it under the terms of the GNU General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// Vulpes is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
// General Public License for more details.
//
// You should have received a copy of the GNU General Public License
// along with Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#ifndef VULPES_DOFS_DOF_HANDLER_HPP_
#define VULPES_DOFS_DOF_HANDLER_HPP_

#include <algorithm>
#include <limits>
#include <random>
#include <type_traits>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/dofs/numbering.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/utils/mpi_wrappers.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vmath.hpp"
#include "vulpes/utils/vvutils.hpp"

namespace {
template <typename FloatType>
struct Statistics {
  FloatType mean;
  FloatType median;
  FloatType min;
  FloatType max;
  FloatType std_dev;
};

template <typename FloatType>
std::ostream& operator<<(std::ostream& os, const Statistics<FloatType>& stats) {
  os << "Min:    " << stats.min << "\n"
     << "Median: " << stats.median << "\n"
     << "Max:    " << stats.max << "\n"
     << "Mean:   " << stats.mean << "\n"
     << "StdDev: " << stats.std_dev << "\n";
  return os;
}

template <typename FloatType>
Statistics<FloatType> calculateStatistics(std::vector<FloatType> data) {
  constexpr FloatType nan = std::numeric_limits<FloatType>::quiet_NaN();
  Statistics<FloatType> stats = {
      .mean = nan, .median = nan, .min = nan, .max = nan, .std_dev = nan};

  if (data.empty()) {
    return stats;
  }

  FloatType sum = 0.0;
  stats.min = data[0];
  stats.max = data[0];

  // Calculate mean, min, and max in one pass
  for (const FloatType& value : data) {
    sum += value;
    if (value < stats.min) {
      stats.min = value;
    }
    if (value > stats.max) {
      stats.max = value;
    }
  }

  stats.mean = sum / data.size();

  // Find the median (need copy to change data order)
  size_t size = data.size();
  std::nth_element(data.begin(), data.begin() + size / 2, data.end());

  if (size % 2 == 0) {
    std::nth_element(data.begin(), data.begin() + size / 2 - 1, data.end());
    stats.median = (data[size / 2] + data[size / 2 - 1]) / 2.0;
  } else {
    stats.median = data[size / 2];
  }

  // Calculate standard deviation
  FloatType variance_sum = 0.0;
  for (const FloatType& value : data) {
    variance_sum += (value - stats.mean) * (value - stats.mean);
  }
  stats.std_dev = std::sqrt(variance_sum / data.size());

  return stats;
}
}  // namespace

namespace vulpes {

namespace dofs {

namespace internal {

// set union with removal of duplicate
template <typename DataType>
std::size_t setUnion(
    const DataType* a,
    std::size_t a_size,
    const DataType* b,
    std::size_t b_size,
    DataType* result) {
  std::size_t i = 0;
  std::size_t j = 0;
  std::size_t k = 0;

  while (i < a_size && j < b_size) {
    if (a[i] < b[j]) {
      // Add unique element from a
      if (k == 0 || result[k - 1] != a[i]) {
        result[k++] = a[i];
      }
      i++;
    } else if (b[j] < a[i]) {
      // Add unique element from b
      if (k == 0 || result[k - 1] != b[j]) {
        result[k++] = b[j];
      }
      j++;
    } else {
      // Both are equal, add only one of them
      if (k == 0 || result[k - 1] != a[i]) {
        result[k++] = a[i];
      }
      i++;
      j++;
    }
  }

  // Add remaining elements from a
  while (i < a_size) {
    if (k == 0 || result[k - 1] != a[i]) {
      result[k++] = a[i];
    }
    i++;
  }

  // Add remaining elements from b
  while (j < b_size) {
    if (k == 0 || result[k - 1] != b[j]) {
      result[k++] = b[j];
    }
    j++;
  }

  return k;
}
}  // namespace internal

template <typename MeshType>
class DofHandler {
 public:
  using index_t = typename MeshType::index_t;
  explicit DofHandler(const MeshType& mesh) : m_mesh(mesh) {}

  template <
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void distributeDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  template <
      std::size_t SubentityDim,
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void distributeSubentityDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
      auto& dof_to_cell);

  template <
      std::size_t Dim,
      typename FloatType,
      typename DofPolicy,
      typename FeSpace>
  void computeNumDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  std::size_t ndofs() const { return m_dof_to_cell.size(); }
  const std::vector<int32_t>& getNnz() const { return m_nnz; }
  const auto& getSparsityPattern() const { return m_sparsity_pattern; }

  void applyRenumbering(
      const RenumberingFunctor<index_t>& renumbering_func, bool reversed);

 protected:
  template <typename FeSpace>
  void computeSparsityPattern();
  auto computeOwnedSparsityPattern();
  void renumberMpiSubdomainWise();

  const MeshType& m_mesh;

  datastructure::CrsMap<index_t, index_t> m_dof_to_cell;
  datastructure::CrsMap<index_t, index_t> m_cell_to_dof;
  datastructure::CrsMap<index_t, index_t> m_sparsity_pattern;

  std::array<index_t, MeshType::self_dim + 2> m_glob_cum_ndof_per_entity = {0};
  std::array<index_t, MeshType::self_dim + 2> m_loc_cum_ndof_per_entity = {0};

  // sparsity pattern data
  std::vector<int32_t> m_nnz;  // Petsc uses `int`s

  // renumbering data in local numbering for old
  using MappingType = std::conditional_t<
      MeshType::parallel(),
      boost::unordered_flat_map<index_t, index_t>,
      std::vector<index_t>>;
  std::vector<index_t> m_old_to_new_numbering;
  MappingType m_new_to_old_numbering;

  ////////////////////////////////////////////////////////////////////////////
  // parallel data
  ////////////////////////////////////////////////////////////////////////////

  // renumbering mapping
  std::vector<index_t> m_local_to_global_dof;
  boost::unordered_flat_map<index_t, index_t> m_global_to_local_dof;

  // in global enumeration
  std::vector<index_t> m_owned_dofs;
  std::vector<index_t> m_shared_dofs;
  // in local enumeration
  std::vector<index_t> m_local_owned_dofs;
  std::vector<index_t> m_local_shared_dofs;

  // global dof offset for owned dofs in the mpi renumbering
  std::size_t m_dof_offset;
  // dofs that belong to owned cells in local enumeration
  std::vector<index_t> m_owned_cells_dofs;

  // matrix partitioning info
  std::size_t m_owning_matrix_rows = 0;

  std::vector<index_t> m_all_old_to_new_numbering;
  std::vector<std::vector<index_t>> m_all_shared_dof;

  std::vector<std::vector<index_t>> m_all_partition_bnd_dofs;
  std::vector<index_t> m_partition_bnd_dofs;
};

template <typename MeshType>
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::computeNumDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space) {
  for (std::size_t d = 0; d < FeSpace::dim + 1; ++d) {
    const auto n_dofs_per_entity = fe_space.getNumDofsForSubdimEntity(d);
    const auto n_glob_entities = m_mesh.nEntity(d);
    auto n_loc_entities = m_mesh.nLocEntity(d);
    if constexpr (MeshType::parallel()) {
      n_loc_entities += m_mesh.nGhostEntity(d);
    }
    std::cout << n_dofs_per_entity << " " << n_glob_entities << std::endl;
    m_glob_cum_ndof_per_entity[d + 1] =
        m_glob_cum_ndof_per_entity[d] + n_dofs_per_entity * n_glob_entities;
    m_loc_cum_ndof_per_entity[d + 1] =
        m_loc_cum_ndof_per_entity[d] + n_dofs_per_entity * n_loc_entities;
  }
}

template <typename MeshType>
template <
    std::size_t SubentityDim,
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::distributeSubentityDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
    auto& dof_to_cell) {
  const index_t n_dofs_per_entity =
      fe_space.getNumDofsForSubdimEntity(SubentityDim);
  if (n_dofs_per_entity > 0) {
    index_t n_loc_entity = m_mesh.nLocEntity(SubentityDim);
    if constexpr (MeshType::parallel()) {
      n_loc_entity += m_mesh.nGhostEntity(SubentityDim);
    }
    // for each entity in the mesh, may be vertex, edge, facet, cell
    for (index_t enty_id = 0; enty_id < n_loc_entity; ++enty_id) {
      // for each dof that belongs to this entity
      for (index_t j = 0; j < n_dofs_per_entity; ++j) {
        // compute global dof id
        index_t global_enty_id = enty_id;
        if constexpr (MeshType::parallel()) {
          global_enty_id = m_mesh.localToGlobal(SubentityDim)[enty_id];
        }
        const auto glob_dof_id = m_glob_cum_ndof_per_entity[SubentityDim] +
                                 global_enty_id * n_dofs_per_entity + j;
        auto loc_dof_id = glob_dof_id;
        if constexpr (MeshType::parallel()) {
          loc_dof_id = m_local_to_global_dof.size();
          m_local_to_global_dof.push_back(glob_dof_id);
          m_global_to_local_dof[glob_dof_id] = loc_dof_id;
        }
        // put the `dof_id` in the `dof_to_cell map`
        if constexpr (SubentityDim == Dim) {
          // we are in a cell, we know to which cell this dof belongs to
          dof_to_cell[loc_dof_id].push_back(global_enty_id);
          // in parallel we must keep track of owned and shared dofs
          if constexpr (MeshType::parallel()) {
            // we own the cell dof if we own the cell
            if (enty_id < m_mesh.nLocEntity(SubentityDim)) {
              m_owned_dofs.push_back(glob_dof_id);
              m_local_owned_dofs.push_back(loc_dof_id);
            } else {
              m_shared_dofs.push_back(glob_dof_id);
              m_local_shared_dofs.push_back(loc_dof_id);
            }
          }
        } else {
          const auto& enty_to_cell_map =
              m_mesh.template getEntityToCellMap<SubentityDim>();
          // loop over all the cells to which this entity belongs to
          for (const auto cell_id : enty_to_cell_map[enty_id]) {
            // facet mappings always have two elements, one of which may be -1
            // in this case we skip it
            if constexpr (SubentityDim == Dim - 1) {
              if (cell_id == static_cast<decltype(cell_id)>(-1)) {
                continue;
              }
            }
            dof_to_cell[loc_dof_id].push_back(cell_id);
            // in parallel we must keep track of owned and shared dofs
            if constexpr (MeshType::parallel()) {
              // if the dof belongs to an entity that is on a ghost cell
              // than it is a shared dof
              const auto local_cell_id = m_mesh.globalToLocal(Dim).at(cell_id);
              if ((local_cell_id >= m_mesh.nLocEntity(Dim)) &&
                  (m_shared_dofs.empty() ||
                   m_shared_dofs.back() != glob_dof_id)) {
                m_shared_dofs.push_back(glob_dof_id);
                m_local_shared_dofs.push_back(loc_dof_id);
              }
            }
          }
          // if the dof is not shared, than it is owned
          if constexpr (MeshType::parallel()) {
            if (!(m_shared_dofs.size() &&
                  (m_shared_dofs.back() == glob_dof_id))) {
              m_owned_dofs.push_back(glob_dof_id);
              m_local_owned_dofs.push_back(loc_dof_id);
            }
          }
        }
      }
    }
  }
}

template <typename MeshType>
template <
    std::size_t Dim,
    typename FloatType,
    typename DofPolicy,
    typename FeSpace>
void DofHandler<MeshType>::distributeDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space) {
  // smallest row size that make sense
  // namely we fill all the space we have in the `SmallVector`
  constexpr std::size_t static_row_size =
      sizeof(std::vector<index_t>) / sizeof(index_t);
  datastructure::CrsMapUncompressed<index_t, static_row_size> dof_to_cell;
  static_assert(FeSpace::dim == MeshType::self_dim);

  // compute total number of DoFs
  std::cout << "compute total number of DoFs" << std::endl;
  computeNumDofs(fe_space);
  std::cout << "DONE compute total number of DoFs" << std::endl;
  dof_to_cell.resize(m_loc_cum_ndof_per_entity[FeSpace::dim + 1]);
  // distribute DoFs
  Profiler::start("entity-loop");
  std::cout << "distributeSubentityDofs<0>" << std::endl;
  distributeSubentityDofs<0>(fe_space, dof_to_cell);
  std::cout << "distributeSubentityDofs<1>" << std::endl;
  if constexpr (FeSpace::dim > 0) {
    distributeSubentityDofs<1>(fe_space, dof_to_cell);
  }
  std::cout << "distributeSubentityDofs<2>" << std::endl;
  if constexpr (FeSpace::dim > 1) {
    distributeSubentityDofs<2>(fe_space, dof_to_cell);
  }
  std::cout << "distributeSubentityDofs<3>" << std::endl;
  if constexpr (FeSpace::dim > 2) {
    distributeSubentityDofs<3>(fe_space, dof_to_cell);
  }
  Profiler::stop("entity-loop");

  std::cout << "compute global_shared_dofs" << std::endl;
  if (MeshType::parallel()) {
    // we sort them because it is easier for rank 0 to use them
    // when computing the global renumbering
    std::vector<index_t> idxs(m_shared_dofs.size());
    std::iota(idxs.begin(), idxs.end(), 0);
    std::sort(idxs.begin(), idxs.end(), [this](auto a, auto b) {
      return m_shared_dofs[a] < m_shared_dofs[b];
    });
    // apply sorting permutation
    std::vector<index_t> tmp(m_shared_dofs.size());
    for (std::size_t i = 0; i < idxs.size(); ++i) {
      tmp[i] = m_shared_dofs[idxs[i]];
    }
    std::swap(tmp, m_shared_dofs);
    for (std::size_t i = 0; i < idxs.size(); ++i) {
      tmp[i] = m_local_shared_dofs[idxs[i]];
    }
    std::swap(tmp, m_local_shared_dofs);
  }

  // invert the dof_to_cell map
  std::cout << "inversion loop" << std::endl;
  Profiler::start("inversion-loop");
  constexpr std::size_t static_buffer_size = vmath::upow(7, FeSpace::dim);
  datastructure::CrsMapUncompressed<index_t, static_buffer_size> cell_to_dof;
  auto n_loc_cell = m_mesh.nLocEntity(FeSpace::dim);
  if constexpr (MeshType::parallel()) {
    n_loc_cell += m_mesh.nGhostEntity(FeSpace::dim);
  }
  cell_to_dof.resize(n_loc_cell);
  for (std::size_t dof_id = 0; dof_id < dof_to_cell.size(); ++dof_id) {
    // we exploit the fact that the dofs are sorted later
    // when we compute the sparsity pattern
    // TODO: is this already sorted if in serial?
    std::sort(dof_to_cell[dof_id].begin(), dof_to_cell[dof_id].end());
    for (const auto global_cell_id : dof_to_cell[dof_id]) {
      auto loc_cell_id = global_cell_id;
      if constexpr (MeshType::parallel()) {
        loc_cell_id = m_mesh.globalToLocal(FeSpace::dim).at(global_cell_id);
      }
      cell_to_dof[loc_cell_id].push_back(dof_id);
    }
  }
  Profiler::stop("inversion-loop");

  std::cout << "compress" << std::endl;
  Profiler::start("compress");
  m_dof_to_cell = dof_to_cell.template compress<index_t>();
  m_cell_to_dof = cell_to_dof.template compress<index_t>();
  Profiler::stop("compress");

  if constexpr (MeshType::parallel()) {
    const auto max_dof_idx =
        m_cell_to_dof.indices()[m_mesh.nLocEntity(MeshType::self_dim)];
    const auto& data = m_cell_to_dof.data();
    boost::unordered_flat_set<index_t> owned_cells_dof(
        data.begin(), data.begin() + max_dof_idx);
    m_owned_cells_dofs.assign(owned_cells_dof.begin(), owned_cells_dof.end());

    // find which dofs lie on the partition
    // i.e. they are both shared and belong to owned cells
    for (auto loc_dof_id : m_owned_cells_dofs) {
      const auto glob_dof_id = m_local_to_global_dof[loc_dof_id];
      const auto it = std::lower_bound(
          m_shared_dofs.begin(), m_shared_dofs.end(), glob_dof_id);
      if ((it != m_shared_dofs.end()) && (*it == glob_dof_id)) {
        m_partition_bnd_dofs.push_back(glob_dof_id);
      }
    }
    std::sort(m_partition_bnd_dofs.begin(), m_partition_bnd_dofs.end());
  }

  std::cout << "computeSparsityPattern" << std::endl;
  Profiler::start("sparsity-pattern");
  computeSparsityPattern<FeSpace>();
  Profiler::stop("sparsity-pattern");
  const auto stats = calculateStatistics(m_nnz);
  std::cout << stats << std::endl;
  std::cout << "renumberMpiSubdomainWise" << std::endl;
  if constexpr (MeshType::parallel()) {
    if (true) {
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
      for (int p = 0; p < mpi::size(); ++p) {
        if (mpi::rank() == p) {
          std::cout << "CrsMap: " << m_owned_cells_dofs.size() << std::endl;
          for (int i : m_owned_cells_dofs) {
            std::cout << p << "Row " << i << " " << m_local_to_global_dof[i]
                      << ": ";
            for (auto e : m_sparsity_pattern[i]) {
              std::cout << m_local_to_global_dof[e] << ", ";
            }
            std::cout << std::endl;
          }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        MPI_Barrier(MPI_COMM_WORLD);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
    }
  }
  if constexpr (MeshType::parallel()) {
    if (false) {
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
      for (int p = 0; p < mpi::size(); ++p) {
        if (mpi::rank() == p) {
          std::cout << "CrsMap: " << m_dof_to_cell.size() << std::endl;
          for (int i = 0; i < m_dof_to_cell.size(); ++i) {
            std::cout << p << "Row " << i << " " << m_local_to_global_dof[i]
                      << ": ";
            for (auto e : m_dof_to_cell[i]) {
              std::cout << e << ", ";
            }
            std::cout << std::endl;
          }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        MPI_Barrier(MPI_COMM_WORLD);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
    }
  }
  if constexpr (MeshType::parallel()) {
    if (false) {
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
      for (int p = 0; p < mpi::size(); ++p) {
        if (mpi::rank() == p) {
          std::cout << "CrsMap: " << m_cell_to_dof.size() << std::endl;
          for (int i = 0; i < m_cell_to_dof.size(); ++i) {
            std::cout << p << "Row " << i << " "
                      << m_mesh.localToGlobal(MeshType::self_dim)[i] << ": ";
            for (auto e : m_cell_to_dof[i]) {
              std::cout << m_local_to_global_dof[e] << ", ";
            }
            std::cout << std::endl;
          }
        }
        MPI_Barrier(MPI_COMM_WORLD);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        MPI_Barrier(MPI_COMM_WORLD);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
    }
  }
  std::cout << std::endl;
  if constexpr (MeshType::parallel()) {
    renumberMpiSubdomainWise();
    if (true) {
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
      for (int p = 0; p < mpi::size(); ++p) {
        if (mpi::rank() == p) {
          std::cout << "CrsMap--sparsity-after: " << m_owned_cells_dofs.size()
                    << std::endl;
          for (int i : m_owned_cells_dofs) {
            std::cout << p << "Row " << i << " " << m_old_to_new_numbering[i]
                      << ": ";
            for (auto e : m_sparsity_pattern[i]) {
              std::cout << e << ", ";
            }
            std::cout << std::endl;
          }
          std::cout << "renumbering" << std::endl;
          assert(m_local_to_global_dof.size() == m_old_to_new_numbering.size());
          for (std::size_t i = 0; i < m_local_to_global_dof.size(); ++i) {
            const auto oldd = m_local_to_global_dof[i];
            const auto neww = m_old_to_new_numbering[i];
            std::cout << oldd << "," << neww << ";";
          }
          std::cout << std::endl;
        }
        MPI_Barrier(MPI_COMM_WORLD);
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        MPI_Barrier(MPI_COMM_WORLD);
      }
      MPI_Barrier(MPI_COMM_WORLD);
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
      MPI_Barrier(MPI_COMM_WORLD);
    }
  }
  std::cout << "done everything" << std::endl;
}

template <typename MeshType>
template <typename FeSpace>
void DofHandler<MeshType>::computeSparsityPattern() {
  static constexpr std::size_t n_max_dofs_per_row = 1048576;
  static std::array<std::array<index_t, n_max_dofs_per_row>, 2> buffers;
  static std::array<std::size_t, 2> buffers_size = {0, 0};
  static std::size_t active_buffer = 0;

  m_nnz.resize(m_dof_to_cell.size());

  // merge all the dofs that belong to this cell (`dofs_view`) and the
  // others (`buffer[active_buffer]`) into the inactive buffer (`buffer[1 -
  // active_buffer]`). We assume the dofs are sorted and we remove
  // duplicates
  const auto updateBuffer = [&](auto dofs_view) {
    // WARNING: this is not thread-safe
    buffers_size[1 - active_buffer] = internal::setUnion(
        dofs_view.data(), dofs_view.size(), buffers[active_buffer].data(),
        buffers_size[active_buffer], buffers[1 - active_buffer].data());
    // at each iteration we swap the source buffer with all the dofs and
    // the destination buffer where we make the union, to avoid an extra
    // copy
    buffers_size[active_buffer] = 0;
    active_buffer = 1 - active_buffer;
  };

  // Helper function to compute the sparsity pattern of a given dof.
  // You MUST reset the static buffers before calling it again.
  const auto computeSparsityForDof = [&](index_t dof_id) {
    // for each cell to which this dof belongs to
    for (index_t global_cell_id : m_dof_to_cell[dof_id]) {
      auto local_cell_id = global_cell_id;
      if constexpr (MeshType::parallel()) {
        local_cell_id = m_mesh.globalToLocal(FeSpace::dim).at(global_cell_id);
      }
      updateBuffer(m_cell_to_dof[local_cell_id]);
      // if there is interaction with also the neighbours
      // e.g. if we are in DG each dof belongs to one cell but there
      // are face couplings
      if constexpr (FeSpace::dofsInteractionDistance()) {
        for (index_t glob_neigh_cell_id : m_mesh.getDualMap()[local_cell_id]) {
          auto loc_neigh_cell_id = glob_neigh_cell_id;
          if constexpr (MeshType::parallel()) {
            loc_neigh_cell_id =
                m_mesh.globalToLocal(FeSpace::dim).at(glob_neigh_cell_id);
          }
          updateBuffer(m_cell_to_dof[loc_neigh_cell_id]);
        }
      }
    }
  };

  // Probe a good static size for the uncompressed map.
  // We compute the sparsity pattern for some random dof ids
  // and check which is the number of nnz at that row.
  // We then ask for a static size that is greater than the average
  constexpr index_t probe_size = 1000;
  index_t nnz = 16;
  if (m_dof_to_cell.size() > probe_size) {
    nnz = 0;
    std::mt19937 gen(0);
    std::uniform_int_distribution<uint64_t> dis(0, m_dof_to_cell.size() - 1);
    for (index_t i = 0; i < probe_size; ++i) {
      const auto random_dof_id = dis(gen);
      computeSparsityForDof(random_dof_id);
      nnz += buffers_size[active_buffer];
      // reset buffers
      buffers_size = {0, 0};
      active_buffer = 0;
    }
    nnz /= probe_size;
  }
  std::cout << "Sparsity pattern probing suggested size: " << nnz << std::endl;
  auto uncompressed_sparsity_pattern =
      datastructure::getUncompressedCrsMapWithStaticStorageGreaterThan<index_t>(
          nnz);
  std::visit(
      [&](auto& map) { map.resize(m_nnz.size()); },
      uncompressed_sparsity_pattern);

  // compute the sparsity pattern for all the dofs
  for (index_t dof_id = 0; dof_id < m_dof_to_cell.size(); ++dof_id) {
    computeSparsityForDof(dof_id);
    const auto nnz_dofid = buffers_size[active_buffer];
    m_nnz[dof_id] = nnz_dofid;
    // copy the sparsity pattern from the static buffer to the uncompressed map
    std::visit(
        [dof_id, nnz_dofid](auto& map) {
          map[dof_id].assign(
              buffers[active_buffer].data(),
              buffers[active_buffer].data() + nnz_dofid);
        },
        uncompressed_sparsity_pattern);
    // reset static buffers
    buffers_size = {0, 0};
    active_buffer = 0;
  }

  // compress the sparsity pattern
  m_sparsity_pattern = std::visit(
      [](const auto& map) { return map.template compress<index_t>(); },
      uncompressed_sparsity_pattern);
}

template <typename MeshType>
void DofHandler<MeshType>::renumberMpiSubdomainWise() {
  const auto size = mpi::size();
  std::cout << "renumberMpiSubdomainWise::pt1" << std::endl;
  // collect the size of owned dofs and the list of shared dofs
  std::vector<std::size_t> cum_dof_offset(size + 1, 0);
  m_all_shared_dof.resize(size);
  m_all_partition_bnd_dofs.resize(size);

  if (mpi::root()) {
    cum_dof_offset[1] = m_owned_dofs.size();
    m_all_shared_dof[0] = m_shared_dofs;
    m_all_partition_bnd_dofs[0] = m_partition_bnd_dofs;
    for (int p = 1; p < size; ++p) {
      const auto owned_dof_p = mpi::recv<std::size_t>(p);
      cum_dof_offset[p + 1] = cum_dof_offset[p] + owned_dof_p;
      mpi::recv(m_all_shared_dof[p], p);
      mpi::recv(m_all_partition_bnd_dofs[p], p);
    }
  } else {
    mpi::send(m_owned_dofs.size(), 0);
    mpi::send(m_shared_dofs, 0);
    mpi::send(m_partition_bnd_dofs, 0);
  }
  // root renumbers the shared dofs and sends them
  std::vector<index_t> shared_renumbering;
  m_dof_offset = 0;
  std::cout << "renumberMpiSubdomainWise::pt2" << std::endl;
  if (mpi::root()) {
    // all the shared dofs without duplicates
    std::vector<index_t> unq_shared_dof;
    std::vector<index_t> shared_dof_belonging_to_p;
    // global-global old to new numbering
    m_all_old_to_new_numbering.resize(m_glob_cum_ndof_per_entity.back(), -1);
    std::vector<index_t> tmp_buffer;

    for (int p = 0; p < size - 1; ++p) {
      // to be numbered, they belong to p
      std::set_difference(
          m_all_partition_bnd_dofs[p].begin(),
          m_all_partition_bnd_dofs[p].end(), unq_shared_dof.begin(),
          unq_shared_dof.end(), std::back_inserter(shared_dof_belonging_to_p));
      // compute the dof offset taking into account the shared between 0 and p
      for (int i = p; i < size; ++i) {
        cum_dof_offset[i + 1] += shared_dof_belonging_to_p.size();
      }
      mpi::send(cum_dof_offset[p + 1], p + 1);
      const auto offset_without_shared =
          cum_dof_offset[p + 1] - shared_dof_belonging_to_p.size();
      for (std::size_t i = 0; i < shared_dof_belonging_to_p.size(); ++i) {
        m_all_old_to_new_numbering[shared_dof_belonging_to_p[i]] =
            offset_without_shared + i;
      }
      // update
      std::set_union(
          unq_shared_dof.begin(), unq_shared_dof.end(),
          m_all_partition_bnd_dofs[p].begin(),
          m_all_partition_bnd_dofs[p].end(), std::back_inserter(tmp_buffer));
      std::swap(unq_shared_dof, tmp_buffer);
      shared_dof_belonging_to_p.resize(0);
      tmp_buffer.resize(0);
    }

    // renumber owning according to offset in sequence for self
    m_old_to_new_numbering.resize(m_local_to_global_dof.size());
    for (std::size_t i = 0; i < m_owned_dofs.size(); ++i) {
      m_old_to_new_numbering[m_global_to_local_dof.at(m_owned_dofs[i])] = i;
      m_all_old_to_new_numbering[m_owned_dofs[i]] = i;
    }

    // recive enumeration from all
    std::vector<index_t> tmp_own_global_old;
    std::vector<index_t> tmp_own_global_new;
    for (int p = 1; p < size; ++p) {
      mpi::recv(tmp_own_global_old, p);
      mpi::recv(tmp_own_global_new, p);
      for (std::size_t i = 0; i < tmp_own_global_old.size(); ++i) {
        m_all_old_to_new_numbering[tmp_own_global_old[i]] =
            tmp_own_global_new[i];
      }
    }
    std::cout << "renumberMpiSubdomainWise::pt2--r0--4" << std::endl;

    // find the enumeration for each proc
    for (int p = 1; p < size; ++p) {
      shared_renumbering.resize(m_all_shared_dof[p].size());
      for (std::size_t i = 0; i < m_all_shared_dof[p].size(); ++i) {
        shared_renumbering[i] =
            m_all_old_to_new_numbering[m_all_shared_dof[p][i]];
      }
      mpi::send(shared_renumbering, p);
    }
    // find the enumeration for self
    shared_renumbering.resize(m_all_shared_dof[0].size());
    for (std::size_t i = 0; i < m_all_shared_dof[0].size(); ++i) {
      shared_renumbering[i] =
          m_all_old_to_new_numbering[m_all_shared_dof[0][i]];
    }

    boost::unordered_flat_set check(
        m_all_old_to_new_numbering.begin(), m_all_old_to_new_numbering.end());
    const auto s = m_all_old_to_new_numbering.size();
    assert(s == check.size());
    assert(
        std::accumulate(check.begin(), check.end(), 0) == ((s * (s - 1)) / 2));
  } else {
    m_dof_offset = mpi::recv<std::size_t>(0);
    // renumber according to offset in sequence
    std::vector<index_t> own_global_old;
    std::vector<index_t> own_global_new;
    m_old_to_new_numbering.resize(m_local_to_global_dof.size());
    for (std::size_t i = 0; i < m_owned_dofs.size(); ++i) {
      const auto glob_own_id = m_owned_dofs[i];
      const auto loc_own_id = m_global_to_local_dof.at(glob_own_id);
      const index_t new_glob_id = i + m_dof_offset;
      m_old_to_new_numbering[loc_own_id] = new_glob_id;
      own_global_old.push_back(glob_own_id);
      own_global_new.push_back(new_glob_id);
    }
    mpi::send(own_global_old, 0);
    mpi::send(own_global_new, 0);
    mpi::recv(shared_renumbering, 0);
  }
  std::cout << "renumberMpiSubdomainWise::pt3" << std::endl;
  // apply the shared dof renumbering
  assert(shared_renumbering.size() == m_shared_dofs.size());
  for (std::size_t i = 0; i < m_shared_dofs.size(); ++i) {
    m_old_to_new_numbering[m_global_to_local_dof.at(m_shared_dofs[i])] =
        shared_renumbering[i];
  }
  std::cout << "renumberMpiSubdomainWise::pt4" << std::endl;
  // invert mapping
  for (std::size_t i = 0; i < m_old_to_new_numbering.size(); ++i) {
    m_new_to_old_numbering[m_old_to_new_numbering[i]] = i;
  }
  std::cout << "rank" << mpi::rank() << std::endl;
  std::cout << "renumberMpiSubdomainWise::pt5 " << m_old_to_new_numbering.size()
            << std::endl;
  // apply renumbering to sparsity pattern
  for (auto& col : m_sparsity_pattern.data()) {
    col = m_old_to_new_numbering[col];
  }
}

template <typename MeshType>
void DofHandler<MeshType>::applyRenumbering(
    const RenumberingFunctor<typename MeshType::index_t>& renumbering_func,
    bool reversed) {
  assert(m_old_to_new_numbering.size() == m_new_to_old_numbering.size());
  using SparsityPatternType = decltype(m_sparsity_pattern);
  SparsityPatternType* sparsity_pattern_ptr = &m_sparsity_pattern;
  std::shared_ptr<SparsityPatternType> owned_sparsity_pattern;
  if (MeshType::parallel()) {
    owned_sparsity_pattern =
        std::make_shared<SparsityPatternType>(computeOwnedSparsityPattern());
    sparsity_pattern_ptr = owned_sparsity_pattern.get();
  }
  const auto [perm, perm_inv] =
      renumbering_func(*sparsity_pattern_ptr, reversed);
  assert(perm.size() == perm_inv.size());
  // apply perm and perm_inv to mappings
  if constexpr (MeshType::parallel()) {
    const auto size = mpi::size();
    // update the old to new for owned dofs
    std::vector<index_t> new_owned_dof_id(m_owned_dofs.size());
    std::vector<index_t> tmp = m_old_to_new_numbering;
    for (std::size_t i = 0; i < perm.size(); ++i) {
      tmp[m_local_owned_dofs[i]] =
          m_old_to_new_numbering[m_local_owned_dofs[perm[i]]];
      new_owned_dof_id[i] = m_old_to_new_numbering[m_local_owned_dofs[perm[i]]];
    }

    std::vector<std::vector<index_t>> all_owned_dofs(size);
    std::vector<index_t> new_shared_numbering;
    if (mpi::root()) {
      all_owned_dofs[0] = m_owned_dofs;
      for (int p = 0; p < size; ++p) {
        if (p > 0) {
          mpi::recv(all_owned_dofs[p], p);
          mpi::recv(new_owned_dof_id, p);
        }
        assert(new_owned_dof_id.size() == all_owned_dofs[p].size());
        for (std::size_t i = 0; i < new_owned_dof_id.size(); ++i) {
          m_all_old_to_new_numbering[all_owned_dofs[p][i]] =
              new_owned_dof_id[i];
        }
      }

      // TODO: apply renumbering also for shared?

      // send new numbering of shared
      for (int p = 1; p < size; ++p) {
        new_shared_numbering.resize(m_all_shared_dof[p].size());
        for (std::size_t i = 0; i < m_all_shared_dof[p].size(); ++i) {
          new_shared_numbering[i] =
              m_all_old_to_new_numbering[m_all_shared_dof[p][i]];
        }
        mpi::send(new_shared_numbering, p);
      }
      // do the same for self
      new_shared_numbering.resize(m_shared_dofs.size());
      for (std::size_t i = 0; i < m_shared_dofs.size(); ++i) {
        new_shared_numbering[i] = m_all_old_to_new_numbering[m_shared_dofs[i]];
      }
    } else {
      mpi::send(m_owned_dofs, 0);
      // new glob ids for m_owned_dofs
      mpi::send(new_owned_dof_id, 0);
      // new enumeration for shared
      mpi::recv(new_shared_numbering, 0);
    }
    // apply new enumeration for shared
    assert(m_local_shared_dofs.size() == new_shared_numbering.size());
    for (std::size_t i = 0; i < m_local_shared_dofs.size(); ++i) {
      m_old_to_new_numbering[m_local_shared_dofs[i]] = new_shared_numbering[i];
    }
    // update sparsity pattern
    m_old_to_new_numbering = std::move(tmp);
    for (auto& col : m_sparsity_pattern.data()) {
      col = m_old_to_new_numbering[m_new_to_old_numbering[col]];
    }
    // invert the old_to_new
    m_new_to_old_numbering.clear();
    for (std::size_t i = 0; i < m_old_to_new_numbering.size(); ++i) {
      m_new_to_old_numbering[m_old_to_new_numbering[i]] = i;
    }
  } else {
    if (m_old_to_new_numbering.size() != perm.size()) {
      m_old_to_new_numbering = std::move(perm);
      m_new_to_old_numbering = std::move(perm_inv);
    } else {
      for (std::size_t i = 0; i < m_old_to_new_numbering.size(); ++i) {
        m_old_to_new_numbering[i] = perm[m_old_to_new_numbering[i]];
        m_new_to_old_numbering[i] = perm_inv[m_new_to_old_numbering[i]];
      }
    }
    m_sparsity_pattern = m_sparsity_pattern.permute(perm, perm_inv);
  }
}

template <typename MeshType>
auto DofHandler<MeshType>::computeOwnedSparsityPattern() {
  if (MeshType::parallel()) {
    // build inverse map (from the local id of an owned dof to the owned id)
    std::vector<index_t> loc_owned_dofs_inv(m_owned_dofs.size(), -1);
    for (std::size_t i = 0; i < m_local_owned_dofs.size(); ++i) {
      loc_owned_dofs_inv[m_local_owned_dofs[i]] = i;
    }
    //
    std::decay_t<decltype(m_sparsity_pattern)> owned_map({}, {});
    const auto& indices = m_sparsity_pattern.indices();
    const auto& data = m_sparsity_pattern.data();
    owned_map.indices().push_back(0);
    for (const auto own_loc_dof_id : m_local_owned_dofs) {
      const auto row_start = indices[own_loc_dof_id];
      const index_t row_size = indices[own_loc_dof_id + 1] - row_start;
      index_t real_size = 0;
      for (index_t j = 0; j < row_size; ++j) {
        const auto glob_id = data[row_start + j];
        const auto it = std::lower_bound(
            m_shared_dofs.begin(), m_shared_dofs.end(), glob_id);
        // if it is not shared, than it is owned
        // shared are many less, thus it is quicker than to search in owned
        if ((it == m_shared_dofs.end()) || (*it != glob_id)) {
          owned_map.data().push_back(
              loc_owned_dofs_inv[m_new_to_old_numbering[glob_id]]);
          real_size++;
        }
      }
      owned_map.indices().push_back(real_size + owned_map.indices().back());
    }
    return owned_map;
  } else {
    return m_sparsity_pattern;
  }
}

}  // namespace dofs

}  // namespace vulpes

#endif  // VULPES_DOFS_DOF_HANDLER_HPP_
