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

#include <limits>
#include <vector>
#include <algorithm>

#include "vulpes/datastructure/crs_map.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/utils/profiler.hpp"
#include "vulpes/utils/vmath.hpp"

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

  template <std::size_t Dim, typename FloatType, typename DofPolicy, typename FeSpace>
  void distributeDofs(const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space);

  std::size_t ndofs() const { return m_dof_to_cell.size(); }
  const std::vector<int32_t>& getNnz() const { return m_nnz; }

 protected:
  template <typename FeSpace>
  void computeSparsityPattern() {
    m_nnz.resize(m_dof_to_cell.size());

    static constexpr std::size_t n_max_dofs_per_cell = 65536;
    static std::array<std::array<index_t, n_max_dofs_per_cell>, 2> buffers;
    static std::array<std::size_t, 2> buffers_size = {0, 0};
    static std::size_t active_buffer = 0;

    for (index_t dof_id = 0; dof_id < m_dof_to_cell.size(); ++dof_id) {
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

      // for each cell to which this dof belongs to
      for (index_t cell_id : m_dof_to_cell[dof_id]) {
        updateBuffer(m_cell_to_dof[cell_id]);
        // if there is interaction with also the neighbours
        // e.g. if we are in DG each dof belongs to one cell but there
        // are face couplings
        if (FeSpace::dofsInteractionDistance()) {
          for (index_t neigh_cell_id : m_mesh.getDualMap()[cell_id]) {
            updateBuffer(m_cell_to_dof[neigh_cell_id]);
          }
        }
      }
      m_nnz[dof_id] = buffers_size[active_buffer];
      // reset buffers
      buffers_size = {0, 0};
      active_buffer = 0;
    }
  }

  const MeshType& m_mesh;
  datastructure::CrsMap<index_t, index_t> m_dof_to_cell;
  datastructure::CrsMap<index_t, index_t> m_cell_to_dof;

  // Petsc uses `int`s
  std::vector<int32_t> m_nnz;
};

template <typename MeshType>
template <std::size_t Dim, typename FloatType, typename DofPolicy, typename FeSpace>
void DofHandler<MeshType>::distributeDofs(
    const fe::FeSpaceBase<Dim, FloatType, DofPolicy, FeSpace>& fe_space) {
  datastructure::CrsMapUncompressed<index_t, 2> dof_to_cell;
  static_assert(FeSpace::dim == MeshType::self_dim);
  std::size_t curr_dof_id = 0;

  Profiler::start("vertex-loop");
  // Loop on vertices
  {
    const auto n_dofs_per_vtx = fe_space.getNumDofsForSubdimEntity(0);
    if (n_dofs_per_vtx > 0) {
      const auto n_vertexes = m_mesh.getVertexes().size();
      dof_to_cell.resize(n_vertexes * n_dofs_per_vtx);
      for (std::size_t vtx_id = 0; vtx_id < n_vertexes; ++vtx_id) {
        // Loop on each dof associated to the vertex
        for (std::size_t j = 0; j < n_dofs_per_vtx; ++j) {
          // Loop on each cell to which this entity belongs to
          for (const auto cell_id : m_mesh.getVtxToCellMap()[vtx_id]) {
            // TODO: add info on the local id
            dof_to_cell[curr_dof_id].push_back(cell_id);
          }
          curr_dof_id++;
        }
      }
    }
  }
  Profiler::stop("vertex-loop");

  Profiler::start("edge-loop");
  // Loop on edges (in 3d)
  if constexpr (MeshType::self_dim > 2) {
    const auto n_dofs_per_edge = fe_space.getNumDofsForSubdimEntity(1);
    if (n_dofs_per_edge > 0) {
      const auto n_edges = m_mesh.getEdgeToCellMap().size();
      dof_to_cell.resize(curr_dof_id + n_edges * n_dofs_per_edge);
      for (index_t edge_id = 0; edge_id < n_edges; ++edge_id) {
        // Loop on each dof associated to the edge
        for (std::size_t j = 0; j < n_dofs_per_edge; ++j) {
          // Loop on each cell to which this entity belongs to
          for (const auto cell_id : m_mesh.getEdgeToCellMap()[edge_id]) {
            // TODO: add info on the local id
            dof_to_cell[curr_dof_id].push_back(cell_id);
          }
          curr_dof_id++;
        }
      }
    }
  }
  Profiler::stop("edge-loop");
  Profiler::start("face-loop");

  // Loop on facets (edges in 2d, faces in 3d)
  if constexpr (MeshType::self_dim > 1) {
    const auto n_dofs_per_facet =
        fe_space.getNumDofsForSubdimEntity(FeSpace::dim - 1);
    if (n_dofs_per_facet > 0) {
      const auto n_facets = m_mesh.getFacetToCellMap().size();
      dof_to_cell.resize(curr_dof_id + n_facets * n_dofs_per_facet);
      for (std::size_t facet_id = 0; facet_id < n_facets; ++facet_id) {
        // Loop on each dof associated to the vertex
        for (std::size_t j = 0; j < n_dofs_per_facet; ++j) {
          // Loop on each cell to which this entity belongs to
          for (const auto cell_id : m_mesh.getFacetToCellMap()[facet_id]) {
            // TODO: add info on the local id
            if (cell_id != static_cast<decltype(cell_id)>(-1)) {
              dof_to_cell[curr_dof_id].push_back(cell_id);
            }
          }
          curr_dof_id++;
        }
      }
    }
  }
  Profiler::stop("face-loop");
  Profiler::start("cell-loop");
  // Loop on cells
  {
    const auto n_dofs_per_cell =
        fe_space.getNumDofsForSubdimEntity(FeSpace::dim);
    if (n_dofs_per_cell > 0) {
      const auto n_cells = m_mesh.numCells();
      dof_to_cell.resize(curr_dof_id + n_cells * n_dofs_per_cell);
      for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
        for (std::size_t j = 0; j < n_dofs_per_cell; ++j) {
          // TODO: add info on the local id
          dof_to_cell[curr_dof_id++].push_back(cell_id);
        }
      }
    }
  }

  if (curr_dof_id != dof_to_cell.size()) {
    dof_to_cell.resize(curr_dof_id);
  }
  Profiler::stop("cell-loop");
  //
  Profiler::start("inversion-loop");
  constexpr std::size_t static_buffer_size = vmath::upow(7, FeSpace::dim);
  datastructure::CrsMapUncompressed<index_t, static_buffer_size> cell_to_dof;
  cell_to_dof.resize(m_mesh.numCells());
  for (std::size_t dof_id = 0; dof_id < dof_to_cell.size(); ++dof_id) {
    std::sort(dof_to_cell[dof_id].begin(), dof_to_cell[dof_id].end());
    for (const auto cell_id : dof_to_cell[dof_id]) {
      cell_to_dof[cell_id].push_back(dof_id);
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

}  // namespace dofs

}  // namespace vulpes

#endif  // VULPES_DOFS_DOF_HANDLER_HPP_
