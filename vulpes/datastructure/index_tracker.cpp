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

#include "vulpes/datastructure/index_tracker.hpp"

#include <algorithm>
#include <vector>

namespace vulpes {
namespace datastructure {

#ifndef INDEX_TRACKER_AS_VECTOR

template <typename IndexType>
IndexTracker<IndexType>::Reference::Reference(
    IndexTracker& tracker, IndexType idx)
    : m_tracker(tracker), m_idx(idx) {}
template <typename IndexType>

IndexTracker<IndexType>::Reference::operator IndexType() const {
  return m_tracker.m_data[m_idx];
}
template <typename IndexType>

IndexTracker<IndexType>::Reference&
IndexTracker<IndexType>::Reference::operator=(IndexType new_v) {
  m_tracker.updateIndex(m_idx, new_v);
  return *this;
}
template <typename IndexType>

IndexTracker<IndexType>::Reference&
IndexTracker<IndexType>::Reference::operator=(const Reference& other) {
  return *this = static_cast<IndexType>(other);
}
template <typename IndexType>

IndexTracker<IndexType>::Reference IndexTracker<IndexType>::operator[](
    IndexType i) {
  assert(i < m_N);
  return Reference(*this, i);
}
template <typename IndexType>

IndexType IndexTracker<IndexType>::operator[](IndexType i) const {
  assert(i < m_N);
  return m_data[i];
}
template <typename IndexType>

std::vector<IndexType> IndexTracker<IndexType>::indicesOf(
    IndexType v, bool sorted) const {
  std::vector<IndexType> result;
  if (v >= m_V) {
    return result;
  }
  for (IndexType i = m_head[v]; i != npos; i = m_next[i]) {
    result.push_back(i);
  }
  if (sorted) {
    // we expect the values often to be in reverse order
    std::reverse(result.begin(), result.end());
    if (!std::is_sorted(result.begin(), result.end())) {
      std::sort(result.begin(), result.end());
    }
  }
  return result;
}
template <typename IndexType>

void IndexTracker<IndexType>::updateIndex(IndexType i, IndexType new_v) {
  assert(i < m_N);
  // values can exceed N - 1 when some classes are empty (e.g. agglomeration of
  // a subset with a segregation tag): grow the list heads
  if (new_v >= m_V) {
    m_V = new_v + 1;
    m_head.resize(m_V, npos);
  }
  IndexType old_v = m_data[i];
  if (new_v == old_v) {
    return;
  }

  if (m_prev[i] != npos) {
    m_next[m_prev[i]] = m_next[i];
  } else {
    m_head[old_v] = m_next[i];
  }
  if (m_next[i] != npos) {
    m_prev[m_next[i]] = m_prev[i];
  }

  m_prev[i] = npos;
  m_next[i] = m_head[new_v];
  if (m_head[new_v] != npos) {
    m_prev[m_head[new_v]] = i;
  }
  m_head[new_v] = i;

  m_data[i] = new_v;
}

#endif

template class IndexTracker<int32_t>;
template class IndexTracker<int64_t>;
template class IndexTracker<uint32_t>;
template class IndexTracker<uint64_t>;

}  // namespace datastructure
}  // namespace vulpes
