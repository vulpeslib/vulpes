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

namespace vulpes {
namespace datastructure {

IndexTracker::Reference::Reference(IndexTracker& tracker, std::size_t idx)
    : m_tracker(tracker), m_idx(idx) {}

IndexTracker::Reference::operator std::size_t() const {
  return m_tracker.m_data[m_idx];
}

IndexTracker::Reference& IndexTracker::Reference::operator=(std::size_t new_v) {
  m_tracker.updateIndex(m_idx, new_v);
  return *this;
}

IndexTracker::Reference& IndexTracker::Reference::operator=(
    const Reference& other) {
  return *this = static_cast<std::size_t>(other);
}

IndexTracker::Reference IndexTracker::operator[](std::size_t i) {
  assert(i < m_N);
  return Reference(*this, i);
}

std::size_t IndexTracker::operator[](std::size_t i) const {
  assert(i < m_N);
  return m_data[i];
}

std::vector<std::size_t> IndexTracker::indicesOf(std::size_t v) const {
  std::vector<std::size_t> result;
  if (v >= m_V) {
    return result;
  }
  for (std::size_t i = m_head[v]; i != npos; i = m_next[i]) {
    result.push_back(i);
  }
  return result;
}

void IndexTracker::updateIndex(std::size_t i, std::size_t new_v) {
  assert(i < m_N);
  assert(new_v < m_V);
  std::size_t old_v = m_data[i];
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

}  // namespace datastructure
}  // namespace vulpes
