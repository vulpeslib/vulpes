#include <gmpxx.h>

#include <array>
#include <cassert>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

#include "OTHER_Q.hpp"
#include "WITHERDEN_VINCENT.hpp"
#include "qrule.hpp"

const QuadratureRule<double, 2> rules[] = {
    RULE_HILLION_I_3_F64, RULE_HILLION_II_3_F64, RULE_STROUD_3_F64};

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

template <size_t N>
QuadratureRule<double, N> make_double_rule_from_mpf(
    const QuadratureRule<mpf_class, N> &input) {
  QuadratureRule<double, N> output;
  output.degree = input.degree;
  output.nodes.resize(input.nodes.size());
  for (size_t i = 0; i < output.nodes.size(); ++i) {
    output.nodes[i].weight = input.nodes[i].weight.get_d();
    for (size_t j = 0; j < N; ++j)
      output.nodes[i].point[j] = input.nodes[i].point[j].get_d();
  }
  return output;
}

template <size_t N>
QuadratureRule<mpf_class, N> make_mpf_rule_from_double(
    const QuadratureRule<double, N> &input) {
  QuadratureRule<mpf_class, N> output;
  output.degree = input.degree;
  output.nodes.resize(input.nodes.size());
  for (size_t i = 0; i < output.nodes.size(); ++i) {
    output.nodes[i].weight = input.nodes[i].weight;
    for (size_t j = 0; j < N; ++j)
      output.nodes[i].point[j] = input.nodes[i].point[j];
  }
  return output;
}

const QuadratureRule<const char *, 2> rules_char[] = {
    RULE_HILLION_I_3_CHAR, RULE_HILLION_II_3_CHAR, RULE_STROUD_3_CHAR};
constexpr auto rules_len = sizeof(rules_char) / sizeof(rules_char[0]);
QuadratureRule<mpf_class, 2> rules_mpf[rules_len];

std::vector<std::vector<mpq_class>> buildIntegrals(size_t deg) {
  std::vector<std::vector<mpq_class>> I;
  I.resize(deg + 1);
  for (auto &i : I) i.resize(deg + 1);

  I[0][0] = mpq_class(2, 1);

  for (size_t i = 0; i < deg; ++i) {
    for (size_t j = 0; j < deg; ++j) {
      if (i == 0 && j == 0) continue;
      // quadrature free rule:
      // volume integral
      mpq_class Ij = (j > 0) ? mpq_class(I[i][j - 1]) : mpq_class(0);
      mpq_class Ii = (i > 0) ? mpq_class(I[i - 1][j]) : mpq_class(0);
      // boundary integral (only on bottom edge, others is zero due to distance
      // from origin (-1, 1))
      mpq_class Ibdr =
          (1 - 2 * (int(j) % 2)) *
          (mpq_class(1, i + 1) + mpq_class(1 - 2 * (int(i) % 2), i + 1));
      I[i][j] = mpq_class(1, i + j + 2) * (2 * Ibdr - i * Ii + j * Ij);
    }
  }
  return I;
}

template <typename T>
T fact(T n) {
  if (n <= T(1)) return T(1);
  return n * fact<T>(n - T(1));
}

template <typename T>
T eval_rule(const QuadratureRule<T, 2> &rule) {
  const size_t deg = rule.degree;
  static std::vector<std::vector<mpq_class>> table;
  if (table.size() < deg + 1) {
    table.resize(deg + 1);
    for (auto &row : table) row.resize(deg + 1);
    for (size_t i = 0; i < deg + 1; ++i) {
      for (size_t j = 0; j < deg + 1; ++j) {
        if (i + j > deg) {
          continue;
        }
        table[i][j] = fact<mpq_class>(i) * fact<mpq_class>(j) /
                      fact<mpq_class>(i + j + 2);
      }
    }
  }

  using real_t = T;

  real_t sum_err = 0.0;
  size_t count = 0;
  for (size_t i = 0; i < deg + 1; ++i) {
    for (size_t j = i; j < deg + 1; ++j) {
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
      mpq_class int_01 = table[i][j];

      if constexpr (std::is_same_v<T, mpf_class>) {
        sum_err += ::abs(integral - mpf_class(int_01));
      } else {
        sum_err += std::abs(integral - mpf_class(int_01).get_d());
      }
    }
  }
  return sum_err;
}

int main() {
  mpf_set_default_prec(128);
  for (size_t i = 0; i < rules_len; ++i)
    rules_mpf[i] = make_mpf_rule_from_str(rules_char[i]);

  // const auto integrals_ex = buildIntegrals(30);

  // for (const auto &rule : rules_mpf) {
  //   using real_t = decltype(rule.nodes[0].weight);
  //   const size_t deg = rule.degree;
  //   real_t max_err = 0.0;
  //   real_t sum_err = 0.0;
  //   size_t count = 0;
  //   for (size_t i = 0; i < deg + 1; ++i) {
  //     for (size_t j = 0; j < deg + 1; ++j) {
  //       if (i + j > deg) {
  //         continue;
  //       }
  //       count++;
  //       real_t integral = 0.0;
  //       for (size_t k = 0; k < rule.nodes.size(); ++k) {
  //         const real_t x = rule.nodes[k].point[0];
  //         const real_t y = rule.nodes[k].point[1];
  //         integral += rule.nodes[k].weight * upow(x, i) * upow(y, j);
  //       }
  //       real_t err = integral - integrals_ex[i][j];
  //       if (err < real_t(0)) err = -err;
  //       if (max_err < err) max_err = err;
  //       sum_err += err;
  //     }
  //   }
  //   std::cout << "deg = " << rule.degree << " size = " << rule.nodes.size()
  //             << " max_err = " << max_err
  //             << " avg_err = " << sum_err / real_t(count) << std::endl;
  // }

  mpf_class learning_rate = 1e-17;
  mpf_class h = 1e-25;
  using quad_t = QuadratureRule<mpf_class, 2>;
  quad_t rule = rules_mpf[0];

  int patience = 1000;
  int waiting = 0;
  double loss_fact = 100.0;
  double factor = 2.0;

  // group the close variables to maintain symmetry
  std::vector<int> to_find;
  for (size_t i = 0; i < rule.nodes.size() * 3; ++i) {
    to_find.push_back(i);
  }
  size_t to_find_count = to_find.size();
  std::vector<std::vector<size_t>> vars;
  while (to_find_count > 0) {
    vars.push_back({});
    for (auto &elem : to_find) {
      if (elem >= 0) {
        vars.back().push_back(elem);
        elem = -1;
        to_find_count--;
        break;
      }
    }
    mpf_class ref_val = ((mpf_class *)(rule.nodes.data()))[vars.back()[0]];
    for (auto &elem : to_find) {
      if (elem == -1) continue;
      mpf_class cur_val = ((mpf_class *)(rule.nodes.data()))[elem];
      if (::abs(ref_val - cur_val) < 1e-14) {
        vars.back().push_back(elem);
        elem = -1;
        to_find_count--;
      }
    }
  }

  mpf_class loss_min = 1.0;
  for (size_t epoch = 0; epoch < 30000; ++epoch) {
    mpf_class loss = eval_rule<mpf_class>(rule);

    if (epoch % 1000 == 0) {
      mpf_class loss_d = eval_rule<mpf_class>(
          make_mpf_rule_from_double(make_double_rule_from_mpf(rule)));

      std::cout << std::setw(7) << epoch << " ";
      std::cout << std::scientific << std::setprecision(2) << loss << " ";
      std::cout << std::scientific << std::setprecision(2) << loss_d << " ";
      std::cout << std::scientific << std::setprecision(2) << loss_fact << " ";
      std::cout << std::scientific << std::setprecision(20);
      std::cout << "| ";
      for (const auto &var : vars) {
        std::cout << ((mpf_class *)(rule.nodes.data()))[var[0]] << " ";
      }
      std::cout << "| ";
      for (const auto &var : vars) {
        std::cout << ((mpf_class *)(rule.nodes.data()))[var[0]].get_d() << " ";
      }
      std::cout << std::endl;
    }

    if (loss < loss_min)
      waiting = 0;
    else
      waiting++;

    if (waiting > patience) {
      waiting = -10000;
      loss_fact *= factor;
    }

    learning_rate = loss / loss_fact;
    if (loss < loss_min) loss_min = loss;

    for (size_t i = 0; i < vars.size(); ++i) {
      quad_t rule_plus = rule;
      quad_t rule_minu = rule;

      for (const auto &var : vars[i]) {
        ((mpf_class *)(rule_plus.nodes.data()))[var] += h;
        ((mpf_class *)(rule_minu.nodes.data()))[var] -= h;
      }

      mpf_class f_plus = eval_rule<mpf_class>(rule_plus);
      mpf_class f_minu = eval_rule<mpf_class>(rule_minu);
      mpf_class gradient_i = (f_plus - f_minu) / (2 * h);

      for (const auto &var : vars[i]) {
        ((mpf_class *)(rule.nodes.data()))[var] -= gradient_i * learning_rate;
      }
    }
  }

  std::cout << "---------------------------------------" << std::endl;
  std::cout << "---------------------------------------" << std::endl;
  std::cout << "---------------------------------------" << std::endl;
  std::cout << "---------------------------------------" << std::endl;

  for (const auto &node : rule.nodes) {
    std::cout << "{{";
    std::cout << node.point[0] * 2 - 1 << ",";
    std::cout << node.point[1] * 2 - 1 << "},";
    std::cout << node.weight * 4 << "}," << std::endl;
  }

  return 0;
}