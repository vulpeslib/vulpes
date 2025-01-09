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
#include <vector>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/dofs/numbering.hpp"
#include "vulpes/fe/fe_space.hpp"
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

template <typename DataType>
std::size_t setUnion(const DataType* a, std::size_t a_size, const DataType* b,
                     std::size_t b_size, DataType* result) {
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

  template <std::size_t Dim, typename FloatType, typename DofPolicy,
            typename FeSpace>
  void distributeDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  template <std::size_t SubentityDim, std::size_t Dim, typename FloatType,
            typename DofPolicy, typename FeSpace>
  void distributeSubentityDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
      auto& dof_to_cell);

  template <std::size_t Dim, typename FloatType, typename DofPolicy,
            typename FeSpace>
  void computeNumDofs(
      const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  std::size_t ndofs() const { return m_dof_to_cell.size(); }
  const std::vector<int32_t>& getNnz() const { return m_nnz; }

 protected:
  template <typename FeSpace>
  void computeSparsityPattern();
  const MeshType& m_mesh;
  datastructure::CrsMap<index_t, index_t> m_dof_to_cell;
  datastructure::CrsMap<index_t, index_t> m_cell_to_dof;
  datastructure::CrsMap<index_t, index_t> m_sparsity_pattern;

  std::array<index_t, MeshType::self_dim + 2> m_cum_ndof_per_entity = {0};

  // Petsc uses `int`s
  std::vector<int32_t> m_nnz;
};

template <typename MeshType>
template <std::size_t Dim, typename FloatType, typename DofPolicy,
          typename FeSpace>
void DofHandler<MeshType>::computeNumDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space) {
  for (std::size_t d = 0; d < FeSpace::dim + 1; ++d) {
    const auto n_dofs_per_entity = fe_space.getNumDofsForSubdimEntity(d);
    const auto n_glob_entities = m_mesh.nEntity(d);
    m_cum_ndof_per_entity[d + 1] =
        m_cum_ndof_per_entity[d] + n_dofs_per_entity * n_glob_entities;
  }
}

template <typename MeshType>
template <std::size_t SubentityDim, std::size_t Dim, typename FloatType,
          typename DofPolicy, typename FeSpace>
void DofHandler<MeshType>::distributeSubentityDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space,
    auto& dof_to_cell) {
  const index_t n_dofs_per_entity =
      fe_space.getNumDofsForSubdimEntity(SubentityDim);
  if (n_dofs_per_entity > 0) {
    const index_t n_loc_entity = m_mesh.nLocEntity(SubentityDim);
    for (index_t enty_id = 0; enty_id < n_loc_entity; ++enty_id) {
      for (index_t j = 0; j < n_dofs_per_entity; ++j) {
        index_t global_enty_id = enty_id;
        if constexpr (MeshType::parallel()) {
          global_enty_id = m_mesh.localToGlobal(SubentityDim)[enty_id];
        }
        const auto dof_id = m_cum_ndof_per_entity[SubentityDim] +
                            global_enty_id * n_dofs_per_entity + j;
        for (const auto cell_id :
             m_mesh.template getEntityToCellMap<SubentityDim>()[enty_id]) {
          if constexpr (SubentityDim == Dim - 1) {
            if (cell_id == static_cast<decltype(cell_id)>(-1)) {
              continue;
            }
          }
          dof_to_cell[dof_id].push_back(cell_id);
        }
      }
    }
  }
}

template <typename MeshType>
template <std::size_t Dim, typename FloatType, typename DofPolicy,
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
  computeNumDofs(fe_space);
  dof_to_cell.resize(m_cum_ndof_per_entity[FeSpace::dim + 1]);

  Profiler::start("entity-loop");
  // Loop on vertices
  distributeSubentityDofs<0>(fe_space, dof_to_cell);
  // Loop on edges
  if constexpr (FeSpace::dim > 1) {
    distributeSubentityDofs<1>(fe_space, dof_to_cell);
  }
  // Loop on faces
  if constexpr (FeSpace::dim > 2) {
    distributeSubentityDofs<2>(fe_space, dof_to_cell);
  }
  Profiler::stop("entity-loop");

  Profiler::start("cell-loop");
  // Loop on cells
  {
    const index_t n_dofs_per_cell =
        fe_space.getNumDofsForSubdimEntity(FeSpace::dim);
    if (n_dofs_per_cell > 0) {
      const index_t n_loc_cell = m_mesh.nLocEntity(FeSpace::dim);
      for (index_t cell_id = 0; cell_id < n_loc_cell; ++cell_id) {
        for (index_t j = 0; j < n_dofs_per_cell; ++j) {
          index_t global_cell_id = cell_id;
          if constexpr (MeshType::parallel()) {
            global_cell_id = m_mesh.localToGlobal(FeSpace::dim)[cell_id];
          }
          const auto dof_id = m_cum_ndof_per_entity[FeSpace::dim] +
                              global_cell_id * n_dofs_per_cell + j;
          dof_to_cell[dof_id].push_back(global_cell_id);
        }
      }
    }
  }
  Profiler::stop("cell-loop");
  //
  Profiler::start("inversion-loop");
  constexpr std::size_t static_buffer_size = vmath::upow(7, FeSpace::dim);
  datastructure::CrsMapUncompressed<index_t, static_buffer_size> cell_to_dof;
  const auto n_loc_cell = m_mesh.nLocEntity(FeSpace::dim);
  cell_to_dof.resize(n_loc_cell);
  for (std::size_t dof_id = 0; dof_id < dof_to_cell.size(); ++dof_id) {
    std::sort(dof_to_cell[dof_id].begin(), dof_to_cell[dof_id].end());
    for (const auto global_cell_id : dof_to_cell[dof_id]) {
      auto loc_cell_id = global_cell_id;
      if constexpr (MeshType::parallel()) {
        loc_cell_id = m_mesh.globalToLocal(FeSpace::dim)[global_cell_id];
      }
      cell_to_dof[loc_cell_id].push_back(dof_id);
    }
  }
  Profiler::stop("inversion-loop");
  //
  Profiler::start("compress");
  m_dof_to_cell = dof_to_cell.template compress<index_t>();
  m_cell_to_dof = cell_to_dof.template compress<index_t>();
  Profiler::stop("compress");

  Profiler::start("sparsity-pattern");
  computeSparsityPattern<FeSpace>();
  Profiler::stop("sparsity-pattern");
  const auto stats = calculateStatistics(m_nnz);
  std::cout << stats << std::endl;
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
      updateBuffer(m_cell_to_dof[global_cell_id]);
      // if there is interaction with also the neighbours
      // e.g. if we are in DG each dof belongs to one cell but there
      // are face couplings
      if constexpr (FeSpace::dofsInteractionDistance()) {
        auto local_cell_id = global_cell_id;
        if constexpr (MeshType::parallel()) {
          local_cell_id = m_mesh.globalToLocal(FeSpace::dim)[global_cell_id];
        }
        for (index_t neigh_cell_id : m_mesh.getDualMap()[local_cell_id]) {
          updateBuffer(m_cell_to_dof[neigh_cell_id]);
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
  std::visit([&](auto& map) { map.resize(m_nnz.size()); },
             uncompressed_sparsity_pattern);

  // compute the sparsity pattern for all the dofs
  for (index_t dof_id = 0; dof_id < m_dof_to_cell.size(); ++dof_id) {
    computeSparsityForDof(dof_id);
    const auto nnz_dofid = buffers_size[active_buffer];
    m_nnz[dof_id] = nnz_dofid;
    // copy the sparsity pattern from the static buffer to the uncompressed map
    std::visit(
        [dof_id, nnz_dofid](auto& map) {
          map[dof_id].assign(buffers[active_buffer].data(),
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

  if (m_sparsity_pattern.size() < 10000) {
    std::cout << m_sparsity_pattern << std::endl;
    const auto numbering =
        computeReverseCuthillMckeeOrdering(m_sparsity_pattern, false);
    const auto kn = computeBoostKingOrdering(m_sparsity_pattern, false);
    const auto cn = computeBoostCuthillMckeeOrdering(m_sparsity_pattern, false);
    std::cout << kn << std::endl;
  }
}

}  // namespace dofs

}  // namespace vulpes

#endif  // VULPES_DOFS_DOF_HANDLER_HPP_
