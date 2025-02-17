// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#ifndef VULPES_DOFS_NUMBERING_HPP_
#define VULPES_DOFS_NUMBERING_HPP_

#include <algorithm>
#include <cassert>
#include <numeric>
#include <utility>
#include <vector>

#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/cuthill_mckee_ordering.hpp>
#include <boost/graph/graph_utility.hpp>
#include <boost/graph/king_ordering.hpp>

#include "vulpes/datastructure/crs_map.hpp"

namespace vulpes {
namespace dofs {

/**
 * @brief A permutation is an index of permutations and their inverse
 */
template <typename T>
using Permutation = std::pair<std::vector<T>, std::vector<T>>;

/**
 * @brief Type of a function that renumbers a CrsMap
 */
template <typename T>
using RenumberingFunctor = std::function<Permutation<T>(
    const datastructure::CrsMap<T, T>& sparsity_pattern, bool reversed)>;

namespace internal {
/**
 * @brief Find the degree of each node (matrix row) in a graph represented
 * by a sparse CSR or CSC matrix.
 */
template <typename T>
std::vector<T> nodeDegrees(
    const std::vector<T>& ind, const std::vector<T>& ptr, T num_rows) {
  std::vector<T> degree(num_rows, 0);
  for (T ii = 0; ii < num_rows; ++ii) {
    degree[ii] = ptr[ii + 1] - ptr[ii];
    for (T jj = ptr[ii]; jj < ptr[ii + 1]; ++jj) {
      if (ind[jj] == ii) {
        // Add one if the diagonal is in row ii
        degree[ii] += 1;
        break;
      }
    }
  }
  return degree;
}
}  // namespace internal

/**
 * @brief Returns the permutation array that orders a sparse CSR matrix
 * in Reverse-Cuthill McKee ordering.
 *
 * heavily inspired by
 * https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.reverse_cuthill_mckee.html
 * https://github.com/scipy/scipy/blob/main/scipy/sparse/csgraph/_reordering.pyx
 *
 * @return Returns a permutation of indices of the CSR matrix
 */
template <typename T>
Permutation<T> computeReverseCuthillMckeeOrdering(
    const datastructure::CrsMap<T, T>& sparsity_pattern, bool reversed) {
  const std::vector<T>& ind = sparsity_pattern.data();
  const std::vector<T>& ptr = sparsity_pattern.indices();
  assert(ptr.size() > 0);
  const T num_rows = ptr.size() - 1;
  std::vector<T> order(num_rows, 0);
  std::vector<T> degree = internal::nodeDegrees(ind, ptr, num_rows);

  // std::sort indices based on degrees
  std::vector<T> inds(num_rows);
  std::iota(inds.begin(), inds.end(), 0);
  std::sort(inds.begin(), inds.end(), [&degree](T i, T j) {
    return degree[i] < degree[j];
  });

  std::vector<T> rev_inds(num_rows);
  for (T i = 0; i < num_rows; ++i) {
    rev_inds[inds[i]] = i;
  }

  const T max_degree = *std::max_element(degree.begin(), degree.end());
  std::vector<T> temp_degrees(max_degree, 0);
  T N = 0;

  // Loop over possible disconnected components
  for (T zz = 0; zz < num_rows; ++zz) {
    if (inds[zz] != static_cast<T>(-1)) {
      T seed = inds[zz];
      order[N++] = seed;
      inds[rev_inds[seed]] = static_cast<T>(-1);

      T level_start = N - 1;
      T level_end = N;

      while (level_start < level_end) {
        for (T ii = level_start; ii < level_end; ++ii) {
          T i = order[ii];
          T N_old = N;

          // Add unvisited neighbors
          for (T jj = ptr[i]; jj < ptr[i + 1]; ++jj) {
            T j = ind[jj];
            if (inds[rev_inds[j]] != static_cast<T>(-1)) {
              inds[rev_inds[j]] = static_cast<T>(-1);
              order[N++] = j;
            }
          }

          // Prepare for insertion sort
          T level_len = 0;
          for (T kk = N_old; kk < N; ++kk) {
            temp_degrees[level_len++] = degree[order[kk]];
          }

          // Perform insertion sort
          for (T kk = 1; kk < level_len; ++kk) {
            T temp = temp_degrees[kk];
            T temp2 = order[N_old + kk];
            T ll = kk;
            while (ll > 0 && temp < temp_degrees[ll - 1]) {
              temp_degrees[ll] = temp_degrees[ll - 1];
              order[N_old + ll] = order[N_old + ll - 1];
              --ll;
            }
            temp_degrees[ll] = temp;
            order[N_old + ll] = temp2;
          }
        }

        level_start = level_end;
        level_end = N;
      }
    }
    if (N == num_rows) {
      break;
    }
  }

  // Reverse the order to get the RCM ordering
  if (!reversed) {
    std::reverse(order.begin(), order.end());
  }

  // compute the direct permutation
  std::vector<T> perm(order.size());
  for (std::size_t c = 0; c < order.size(); ++c) {
    perm[order[c]] = c;
  }

  return {perm, order};
}

namespace boosttypes {
using boost::adjacency_list;
using boost::default_color_type;
using boost::property;
using boost::undirectedS;
using boost::vecS;
using boost::vertex_color_t;
using boost::vertex_degree_t;

using Graph = adjacency_list<
    vecS,
    vecS,
    undirectedS,
    boost::property<
        vertex_color_t,
        default_color_type,
        boost::property<vertex_degree_t, int>>>;
using GraphDegree = property_map<Graph, vertex_degree_t>::type;
using GraphIndex = property_map<Graph, vertex_index_t>::type;
using Vertex = graph_traits<Graph>::vertex_descriptor;
using size_type = graph_traits<Graph>::vertices_size_type;

using Pair = std::pair<size_type, size_type>;
}  // namespace boosttypes

namespace internal {
template <typename T>
void createGraph(
    const datastructure::CrsMap<T, T>& sparsity_pattern,
    boosttypes::Graph& graph,
    boosttypes::GraphDegree& graph_degree) {
  for (T row = 0; row < sparsity_pattern.size(); ++row) {
    for (const auto col : sparsity_pattern[row]) {
      boost::add_edge(row, col, graph);
    }
  }

  boosttypes::graph_traits<boosttypes::Graph>::vertex_iterator ui, ui_end;

  graph_degree = get(boost::vertex_degree, graph);
  for (boost::tie(ui, ui_end) = vertices(graph); ui != ui_end; ++ui) {
    graph_degree[*ui] = degree(*ui, graph);
  }
}
}  // namespace internal

/**
 * @brief Returns the permutation array that orders a sparse CSR matrix
 * in King ordering as implemented by boost.
 *
 * @return Returns a permutation of indices of the CSR matrix
 */
template <typename T>
Permutation<T> computeBoostKingOrdering(
    const datastructure::CrsMap<T, T>& sparsity_pattern,
    bool reversed_numbering) {
  boosttypes::Graph graph(sparsity_pattern.size());
  boosttypes::GraphDegree graph_degree;

  internal::createGraph(sparsity_pattern, graph, graph_degree);

  boosttypes::GraphIndex index_map = boost::get(boost::vertex_index, graph);

  std::vector<boosttypes::Vertex> inv_perm(boost::num_vertices(graph));
  std::vector<T> new_dof_indices(boost::num_vertices(graph));

  if (reversed_numbering) {
    boost::king_ordering(graph, inv_perm.begin());
  } else {
    boost::king_ordering(graph, inv_perm.rbegin());
  }

  for (boosttypes::size_type c = 0; c != inv_perm.size(); ++c) {
    new_dof_indices[index_map[inv_perm[c]]] = c;
  }

  return {new_dof_indices, std::vector<T>(inv_perm.begin(), inv_perm.end())};
}

/**
 * @brief Returns the permutation array that orders a sparse CSR matrix
 * in Reverse-Cuthill McKee ordering as implemented by boost.
 *
 * @return Returns a permutation of indices of the CSR matrix
 *
 */
template <typename T>
Permutation<T> computeBoostCuthillMckeeOrdering(
    const datastructure::CrsMap<T, T>& sparsity_pattern,
    bool reversed_numbering) {
  boosttypes::Graph graph(sparsity_pattern.size());
  boosttypes::GraphDegree graph_degree;

  internal::createGraph(sparsity_pattern, graph, graph_degree);

  boosttypes::GraphIndex index_map = boost::get(boost::vertex_index, graph);

  std::vector<boosttypes::Vertex> inv_perm(boost::num_vertices(graph));
  std::vector<T> new_dof_indices(boost::num_vertices(graph));

  if (reversed_numbering) {
    boost::cuthill_mckee_ordering(
        graph, inv_perm.begin(), boost::get(boost::vertex_color, graph),
        boost::make_degree_map(graph));
  } else {
    boost::cuthill_mckee_ordering(
        graph, inv_perm.rbegin(), boost::get(boost::vertex_color, graph),
        boost::make_degree_map(graph));
  }

  for (boosttypes::size_type c = 0; c != inv_perm.size(); ++c) {
    new_dof_indices[index_map[inv_perm[c]]] = c;
  }

  return {new_dof_indices, std::vector<T>(inv_perm.begin(), inv_perm.end())};
}

}  // namespace dofs
}  // namespace vulpes

#endif  // VULPES_DOFS_NUMBERING_HPP_
