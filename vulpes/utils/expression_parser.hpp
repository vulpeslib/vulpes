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

#ifndef VULPES_UTILS_EXPRESSION_PARSER_HPP_
#define VULPES_UTILS_EXPRESSION_PARSER_HPP_

#include <mathpresso/mathpresso.h>

namespace vulpes {

template <size_t N>
class ExpressionParser {
 public:
  ExpressionParser(
      const std::string& expression,
      const std::array<std::string_view, N>& variable_names) {
    m_context.addBuiltIns();
    for (size_t i = 0; i < N; ++i) {
      m_context.addVariable(variable_names[i].data(), i);
    }

    auto err =
        m_expr.compile(m_context, expression.c_str(), mathpresso::kNoOptions);
    if (err != mathpresso::kErrorOk) {
      throw std::runtime_error(
          "Failed to compile expression: " + std::to_string(err));
    }
  }

  double evaluate(double* data) const { return m_expr.evaluate(data); }

 private:
  mathpresso::Context m_context;
  mathpresso::Expression m_expr;
};

}  // namespace vulpes

#endif  // VULPES_UTILS_EXPRESSION_PARSER_HPP_
