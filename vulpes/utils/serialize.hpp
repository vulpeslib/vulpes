// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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

#ifndef VULPES_UTILS_SERIALIZE_HPP_
#define VULPES_UTILS_SERIALIZE_HPP_

#include <utility>
#include <vector>

#include <Eigen/Dense>

#include <boost/unordered/unordered_flat_map.hpp>

namespace boost {
namespace serialization {
/**
 * @brief Serialize with boost an Eigen Vector of static size.
 */
template <class Archive, typename Scalar, int Size>
void serialize(
    Archive& ar, Eigen::Matrix<Scalar, Size, 1>& vec, const unsigned int) {
  for (int i = 0; i < Size; ++i) {
    ar& vec[i];
  }
}

/**
 * @brief Serialize with boost a boost::unordered_flat_map.
 */
template <class Archive, typename Key, typename Value>
void serialize(
    Archive& ar,
    boost::unordered_flat_map<Key, Value>& map,
    const unsigned int) {
  std::vector<std::pair<Key, Value>> vec;

  if (Archive::is_saving::value) {
    vec.insert(vec.end(), map.begin(), map.end());
  }

  ar & vec;

  if (Archive::is_loading::value) {
    map.clear();
    for (const auto& pair : vec) {
      map.insert(pair);
    }
  }
}
}  // namespace serialization
}  // namespace boost

#endif  // VULPES_UTILS_SERIALIZE_HPP_
