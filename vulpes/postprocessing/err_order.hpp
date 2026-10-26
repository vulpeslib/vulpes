// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors.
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
// Author: Pedro Peixoto <ppeixoto@usp.br>
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#ifndef VULPES_POSTPROCESSING_ERR_ORDER_HPP_
#define VULPES_POSTPROCESSING_ERR_ORDER_HPP_

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace postprocessing {

/**
 * @brief Estimate convergence orders from a sequence of errors and mesh sizes.
 *
 * For consecutive refinement levels i and i+1, the order is computed as
 * log(err[i] / err[i+1]) / log(h[i] / h[i+1]).
 *
 * @param err Error values, one per refinement level (size >= 1).
 * @param h   Mesh diameters corresponding to each level (same size as err).
 * @return Vector of orders, size = err.size() - 1 (empty for a single level).
 * @throws std::invalid_argument if sizes are mismatched or zero.
 */
inline std::vector<double> computeOrder(
    const std::vector<double>& err, const std::vector<double>& h) {
  if (err.empty() || err.size() != h.size()) {
    throw std::invalid_argument(
        "Vectors err and h must have the same non-zero size.");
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

/**
 * @brief Print a unified convergence table for one or more named error series.
 *
 * Each entry in @p series is a (column_name, error_vector) pair. Convergence
 * orders are computed internally between consecutive refinement levels.
 * Format: scientific notation (3 sig-figs) for errors, fixed (2 d.p.) for
 * orders, "---" on the first row where no order is available.
 *
 * @param h_vec        Mesh diameters, one per refinement level.
 * @param series       Named error series to display. All vectors must match
 * h_vec.
 * @param output_dir   If non-empty, the table is also saved as a CSV in this
 *                     directory (created if it does not exist).
 * @param filename_stem Base name of the CSV file without extension.
 */
inline void printConvergenceTable(
    const std::vector<double>& h_vec,
    const std::vector<std::pair<std::string, std::vector<double>>>& series,
    const std::string& output_dir = "",
    const std::string& filename_stem = "convergence") {
  std::vector<std::vector<double>> orders;
  orders.reserve(series.size());
  for (const auto& [name, errors] : series) {
    orders.push_back(computeOrder(errors, h_vec));
  }
  if (!mpi::root()) {
    return;
  }

  constexpr int w_h = 12;
  constexpr int w_err = 15;
  constexpr int w_ord = 10;
  const int total_width =
      w_h + static_cast<int>(series.size()) * (w_err + w_ord);

  std::cout << "\n========== Convergence Table ==========\n";
  std::cout << std::setw(w_h) << "h";
  for (const auto& [name, errs] : series) {
    std::cout << std::setw(w_err) << name << std::setw(w_ord) << "Order";
  }
  std::cout << "\n" << std::string(total_width, '-') << "\n";

  for (std::size_t i = 0; i < h_vec.size(); ++i) {
    std::cout << std::scientific << std::setprecision(3) << std::setw(w_h)
              << h_vec[i];
    for (std::size_t s = 0; s < series.size(); ++s) {
      std::cout << std::scientific << std::setprecision(3) << std::setw(w_err)
                << series[s].second[i];
      if (i == 0) {
        std::cout << std::setw(w_ord) << "---";
      } else {
        std::cout << std::fixed << std::setprecision(2) << std::setw(w_ord)
                  << orders[s][i - 1];
      }
    }
    std::cout << "\n";
  }
  std::cout << std::endl;

  if (!output_dir.empty()) {
    std::filesystem::create_directories(output_dir);
    const std::string csv_path = output_dir + "/" + filename_stem + ".csv";
    std::ofstream csv(csv_path);
    if (!csv.is_open()) {
      std::cerr << "WARNING: could not write " << csv_path << "\n";
      return;
    }
    csv << "h";
    for (const auto& [name, errs] : series) {
      csv << "," << name << ",order_" << name;
    }
    csv << "\n";
    for (std::size_t i = 0; i < h_vec.size(); ++i) {
      csv << h_vec[i];
      for (std::size_t s = 0; s < series.size(); ++s) {
        csv << "," << series[s].second[i] << ",";
        if (i > 0) {
          csv << orders[s][i - 1];
        }
      }
      csv << "\n";
    }
    std::cout << "Convergence table saved to " << csv_path << "\n";
  }
}

}  // namespace postprocessing
}  // namespace vulpes

#endif  // VULPES_POSTPROCESSING_ERR_ORDER_HPP_
