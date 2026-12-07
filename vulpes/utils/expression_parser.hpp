// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the Vulpes authors.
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

#ifndef VULPES_UTILS_EXPRESSION_PARSER_HPP_
#define VULPES_UTILS_EXPRESSION_PARSER_HPP_

#include <mathpresso/mathpresso.h>

#include <stdexcept>
#include <string>
#include <utility>

namespace vulpes {
namespace vutils {

/**
 * @brief Compiles and evaluates a scalar math expression at runtime.
 *
 * Wraps mathpresso to compile a textual expression referencing exactly `N`
 * named double variables, then evaluate it repeatedly against raw data
 * buffers without re-parsing.
 *
 * @tparam N Number of variables the expression depends on.
 */
template <size_t N>
class ExpressionParser {
 public:
  /**
   * @brief Compile an expression given as a C string.
   * @tparam Args Pack of variable names (convertible to `std::string_view`),
   *         must contain exactly `N` names.
   * @param expression The math expression to compile.
   * @param args Names of the `N` variables referenced by `expression`, in
   *        the order they appear in the `data` buffer passed to evaluate().
   * @throws std::runtime_error if compilation fails.
   */
  template <typename... Args>
  explicit ExpressionParser(const char* expression, Args&&... args) {
    init(expression, args...);
  }
  /**
   * @brief Compile an expression given as a std::string.
   * @tparam Args Pack of variable names (convertible to `std::string_view`),
   *         must contain exactly `N` names.
   * @param expression The math expression to compile.
   * @param args Names of the `N` variables referenced by `expression`, in
   *        the order they appear in the `data` buffer passed to evaluate().
   * @throws std::runtime_error if compilation fails.
   */
  template <typename... Args>
  explicit ExpressionParser(const std::string& expression, Args&&... args) {
    init(expression.c_str(), args...);
  }

  /**
   * @brief Evaluate the compiled expression against a data buffer.
   * @param data Pointer to `N` contiguous doubles, one per variable, in the
   *        order given to the constructor.
   * @return The expression's numeric result.
   */
  double evaluate(const double* data) const {
    return m_expr.evaluate(const_cast<double*>(data));
  }

 private:
  /**
   * @brief Register variables and compile the expression.
   * @tparam Args Pack of variable names, must contain exactly `N` names.
   * @param expression The math expression to compile.
   * @param args Names of the `N` variables referenced by `expression`.
   * @throws std::runtime_error if compilation fails.
   */
  template <typename... Args>
  void init(const char* expression, Args&&... args) {
    static_assert(
        sizeof...(Args) == N, "Incorrect number of variable names provided");
    m_context.addBuiltIns();
    std::array<std::string_view, N> variable_names{std::forward<Args>(args)...};
    for (size_t i = 0; i < N; ++i) {
      m_context.addVariable(variable_names[i].data(), i * sizeof(double));
    }

    const auto options = mathpresso::kNoOptions;
    auto err = m_expr.compile(m_context, expression, options);
    if (err != mathpresso::kErrorOk) {
      throw std::runtime_error(
          "Failed to compile expression: '" + std::string(expression) +
          "'. Error: " + std::to_string(err));
    }
  }

  mathpresso::Context m_context;
  mathpresso::Expression m_expr;
};

}  // namespace vutils
}  // namespace vulpes

#endif  // VULPES_UTILS_EXPRESSION_PARSER_HPP_
