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
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#ifndef VULPES_POSTPROCESSING_ERR_ORDER_HPP_
#define VULPES_POSTPROCESSING_ERR_ORDER_HPP_

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vulpes {
namespace postprocessing {

std::vector<double> computeOrder(
    const std::vector<double>& err, const std::vector<double>& h) {
  if (err.size() < 2 || h.size() < 2 || err.size() != h.size()) {
    throw std::invalid_argument(
        "Vectors err and h must have the same size and at least two elements.");
  }

  std::vector<double> orders;
  std::size_t n = err.size() - 1;

  for (std::size_t i = 0; i < n; ++i) {
    double ratio_err = err[i] / err[i + 1];
    double ratio_h = h[i] / h[i + 1];
    orders.push_back(std::log(ratio_err) / std::log(ratio_h));
  }

  return orders;
}

}  // namespace postprocessing
}  // namespace vulpes

#endif  // VULPES_POSTPROCESSING_ERR_ORDER_HPP_
