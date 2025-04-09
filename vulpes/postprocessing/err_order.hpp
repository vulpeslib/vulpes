#ifndef VULPES_POSTPROCESSING_ERR_ORDER_HPP_
#define VULPES_POSTPROCESSING_ERR_ORDER_HPP_

#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <vector>

namespace vulpes {
namespace postprocessing {

std::vector<double> compute_order(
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
