#include <gmpxx.h>

#include "qrule.hpp"

template <typename T, size_t dim>
QuadratureRule<T, dim> grundamm_moeller(size_t deg) {
  // works only for odd degree
  if (deg % 2 == 0) deg++;
  size_t order = (deg - 1) / 2;
  // pre-compute exponents of monomial of order up to `order` (grouped by order)
  std::vector<std::vector<std::array<int, dim>>> ordered_exponents(order + 1);
  for (size_t i = 0; i < upow(order, dim); ++i) {
    std::array<int, dim> exponent;
    int idx = i;
    int sum = 0;
    // write `i` in radix `order`
    for (int d = 0; d < dim; ++d) {
      int digit = idx % order;
      idx /= order;
      exponent[d] = digit;
      sum += digit;
    }
    // we are generating the cartesian product, skip if order too high
    if (sum > order) continue;
    ordered_exponents[sum].push_back(exponent);
  }
  // compute rule
  QuadratureRule<T, dim> rule;
  rule.degree = deg;
  for (size_t i = 0; i <= order; ++i) {
    mpq_class num = (1 - 2 * (i % 2)) * upow(mpq_class(deg + dim - 2 * i), deg);
    mpq_class den = (upow(mpq_class(2), 2 * order) * factorial(mpq_class(i)) *
                     factorial(mpq_class(deg + dim - i)));
    mpq_class weight = num / den;

    std::array<T, dim> node;
    for (const auto &exponent : ordered_exponents[order - i]) {
      for (size_t d = 0; d < dim; ++d) {
        node[d] = mpq_class(2 * exponent[d] + 1, deg + dim - 2 * i);
      }
      rule.nodes.emplace_back(node, weight);
    }
  }

  // normalize weights
  T weights_sum = 0.0;
  for (const auto &node : rule.nodes) weights_sum += node.weight;
  for (auto &node : rule.nodes) node.weight /= weights_sum;

  // rescale in (-1, -1) (-1, 1) (1, -1)

  return rule;
}

int main() {
  const auto rule = grundamm_moeller<mpf_class, 3>(20);
  return 0;
}