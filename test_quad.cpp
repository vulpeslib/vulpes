#include <gmpxx.h>

#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "WITHERDEN_VINCENT.hpp"
#include "OTHER_Q.hpp"

#include "qrule.hpp"

const QuadratureRule<double, 2> rules[] = {
    RULE_HILLION_I_3_F64,
    RULE_HILLION_II_3_F64,
    RULE_STROUD_3_F64
};

template <size_t N>
QuadratureRule<mpf_class, N> make_mpf_rule_from_str(
    const QuadratureRule<const char *, N> &input) {
  QuadratureRule<mpf_class, N> output;
  output.degree = input.degree;
  output.nodes.resize(input.nodes.size());
  for (size_t i = 0; i < output.nodes.size(); ++i) {
    output.nodes[i].weight = mpf_class(input.nodes[i].weight);
    for (size_t j = 0; j < N; ++j)
      output.nodes[i].point[j] = mpf_class(input.nodes[i].point[j]);
  }
  return output;
}

const QuadratureRule<const char *, 2> rules_char[] = {
    RULE_HILLION_I_3_CHAR,
    RULE_HILLION_II_3_CHAR,
    RULE_STROUD_3_CHAR
};
constexpr auto rules_len = sizeof(rules_char) / sizeof(rules_char[0]);
QuadratureRule<mpf_class, 2> rules_mpf[rules_len];

template <typename T>
T upow(T base, size_t exp) {
  T result = T(1);
  while (exp > 0) {
    if (exp & 1) {
      result *= base;
    }
    base *= base;
    exp >>= 1;
  }
  return result;
}

std::vector<std::vector<mpq_class>> buildIntegrals(size_t deg) {
  std::vector<std::vector<mpq_class>> I;
  I.resize(deg + 1);
  for (auto &i : I) i.resize(deg + 1);

  I[0][0] = mpq_class(2, 1);

  for (size_t i = 0; i < deg; ++i) {
    for (size_t j = 0; j < deg; ++j) {
      if (i == 0 && j == 0) continue;
      mpq_class Ij = (j > 0) ? mpq_class(I[i][j - 1]) : mpq_class(0);
      mpq_class Ii = (i > 0) ? mpq_class(I[i - 1][j]) : mpq_class(0);
      mpq_class Ibdr =
          (1 - 2 * (int(j) % 2)) *
          (mpq_class(1, i + 1) + mpq_class(1 - 2 * (int(i) % 2), i + 1));
      I[i][j] = mpq_class(1, i + j + 2) * (2 * Ibdr - i * Ii + j * Ij);
      std::cout << i << " " << j << " " << I[i][j] << " " << Ii << " " << Ij
                << " " << Ibdr << std::endl;
    }
  }
  return I;
}

template<typename T>
T fact(T n) {
  if(n <= T(1))
    return T(1);
  return n * fact<T>(n - T(1));
}

int main() {
  mpf_set_default_prec(256);
  for (size_t i = 0; i < rules_len; ++i)
    rules_mpf[i] = make_mpf_rule_from_str(rules_char[i]);

  const auto integrals_ex = buildIntegrals(30);

  for (const auto &rule : rules_mpf) {
    using real_t = decltype(rule.nodes[0].weight);
    const size_t deg = rule.degree;
    real_t max_err = 0.0;
    real_t sum_err = 0.0;
    size_t count = 0;
    for (size_t i = 0; i < deg + 1; ++i) {
      for (size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        count++;
        real_t integral = 0.0;
        for (size_t k = 0; k < rule.nodes.size(); ++k) {
          const real_t x = rule.nodes[k].point[0];
          const real_t y = rule.nodes[k].point[1];
          integral += rule.nodes[k].weight * upow(x, i) * upow(y, j);
        }
        mpq_class int_01 = fact<mpq_class>(i)  * fact<mpq_class>(j + 1) / fact<mpq_class>(i + j + 2) / mpq_class(j + 1);
        real_t err = integral - mpf_class(int_01); //integrals_ex[i][j];
        if (err < real_t(0)) err = -err;
        if (max_err < err) max_err = err;
        sum_err += err;
      }
    }
    std::cout << "deg = " << rule.degree << " size = " << rule.nodes.size()
              << " max_err = " << max_err
              << " avg_err = " << sum_err / real_t(count) << std::endl;
  }
  return 0;
}