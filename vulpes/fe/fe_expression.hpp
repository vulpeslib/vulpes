// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#ifndef VULPES_FE_FE_EXPRESSION_HPP_
#define VULPES_FE_FE_EXPRESSION_HPP_

#include <cstddef>
#include <string_view>

#include "vulpes/fe/fe_space.hpp"
#include "vulpes/fe/fe_values.hpp"

namespace vulpes {
namespace fe {

namespace internal {
constexpr const char num2str[][3] = {"00", "01", "02", "03", "04", "05",
                                     "06", "07", "08", "09", "10", "11",
                                     "12", "13", "14", "15"};
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename FeExpression>
class FeExpressionBase {
 public:
  static constexpr bool is_leaf = false;
  constexpr const auto &feSpace() const { return self().feSpace(); }

  decltype(auto) evaluate(const FeValues<Dim> &fe_values, std::size_t i,
                          std::size_t j, std::size_t q) const {
    return self().evaluate(i, j, q);
  }
  constexpr UpdateFlags computeUpdateFlags() const {
    return self().computeUpdateFlags();
  }
  constexpr std::size_t computeOrder() const { return self().computeOrder(); }
  constexpr std::size_t strlen() const { return self().strlen(); }
  constexpr void strbuild(char *buffer) const {
    return self().strbuild(buffer);
  }
  const std::string &str() {
    if (m_str.length() == 0) {
      m_str.resize(strlen());
      strbuild(m_str.data());
    }
    return m_str;
  }

 protected:
  const FeExpression &self() const {
    return static_cast<FeExpression const &>(*this);
  }
  std::string m_str;
};

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename FeSpace, bool IsTest = false>
class FeExpressionFunc
    : public FeExpressionBase<Dim, FeExpressionFunc<Dim, FeSpace, IsTest>> {
 public:
  static constexpr bool is_leaf = true;

  constexpr FeExpressionFunc(const FeSpace &fe_space)
      : m_id(FeExpressionFunc::id++), m_fe_space(fe_space) {
    m_str[1] = internal::num2str[m_id][0];
    m_str[2] = internal::num2str[m_id][1];
    m_str[4] = internal::num2str[Dim][1];
    if constexpr (IsTest) {
      m_str[0] = 'v';
    } else {
      m_str[0] = 'u';
    }
  };
  FeExpressionFunc(const FeExpressionFunc &) = delete;
  FeExpressionFunc &operator=(const FeExpressionFunc &) = delete;
  FeExpressionFunc(FeExpressionFunc &&) = delete;
  FeExpressionFunc &operator=(FeExpressionFunc &&) = delete;

  constexpr const FeSpace &feSpace() const { return m_fe_space; }

  decltype(auto) evaluate(const FeValues<Dim> &fe_values, std::size_t i,
                          std::size_t j, std::size_t q) const {
    if constexpr (IsTest) {
      return fe_values.template getShapeEval<Scalar>()(j, q);
    } else {
      return fe_values.template getShapeEval<Scalar>()(i, q);
    }
  }

  constexpr UpdateFlags computeUpdateFlags() const { return UpdateValues; }
  constexpr std::size_t computeOrder() const { return m_fe_space.order(); }

  decltype(auto) evaluatePoly(std::size_t i, std::size_t j) const {
    if constexpr (IsTest) {
      return m_fe_space.getBasis()[j];
    } else {
      return m_fe_space.getBasis()[i];
    }
  }

  decltype(auto) evaluatePolyCoef() const { return 1.0; }

  constexpr std::size_t strlen() const { return 6; }
  constexpr void strbuild(char *buffer) const {
    std::copy(m_str, m_str + strlen(), buffer);
  }

 protected:
  inline static std::size_t id = 0;
  const std::size_t m_id;
  char m_str[6] = "_____";
  const FeSpace &m_fe_space;
};

template <typename DofPolicy, typename FeSpace>
using TrialFunction = FeExpressionFunc<
    FeSpace::dim,
    FeSpaceBase<FeSpace::dim, typename FeSpace::real_t, DofPolicy, FeSpace>,
    false>;

template <typename DofPolicy, typename FeSpace>
using TestFunction = FeExpressionFunc<
    FeSpace::dim,
    FeSpaceBase<FeSpace::dim, typename FeSpace::real_t, DofPolicy, FeSpace>,
    true>;

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename FeSpace, bool IsTest = false>
class FeExpressionGradFunc
    : public FeExpressionBase<Dim, FeExpressionGradFunc<Dim, FeSpace, IsTest>> {
 public:
  static constexpr bool is_leaf = false;

  FeExpressionGradFunc(const FeExpressionFunc<Dim, FeSpace, IsTest> &w)
      : m_w(w) {}

  constexpr const auto &feSpace() const { return m_w.feSpace(); }

  decltype(auto) evaluate(const FeValues<Dim> &fe_values, std::size_t i,
                          std::size_t j, std::size_t q) const {
    if constexpr (IsTest) {
      return fe_values.template getShape<Grad>()(j, q);
    } else {
      return fe_values.template getShape<Grad>()(i, q);
    }
  }

  constexpr UpdateFlags computeUpdateFlags() const { return UpdateGradients; }
  constexpr std::size_t computeOrder() const { return m_w.computeOrder() - 1; }

  decltype(auto) evaluatePoly(std::size_t i, std::size_t j) const {
    // WARNING, TODO
    // we are not caching the gradient, however the polynomial expression
    // evaluation should be cached in a dictionary, thus, this overhead
    // should be seldomly encountered
    if constexpr (IsTest) {
      return feSpace().getBasis()[j].gradient();
    } else {
      return feSpace().getBasis()[i].gradient();
    }
  }

  decltype(auto) evaluatePolyCoef(const FeValues<Dim> &fe_values) const {
    return fe_values.getMapping().jacobianInv({});
  }

  constexpr std::size_t strlen() const { return 6 + m_w.strlen(); }
  constexpr void strbuild(char *buffer) const {
    static constexpr std::string_view pre = "grad(";
    std::copy(std::begin(pre), std::end(pre), buffer);
    m_w.strbuild(buffer + pre.length());
    buffer[strlen() - 1] = ')';
  }

 protected:
  const FeExpressionFunc<Dim, FeSpace, IsTest> &m_w;
};

template <std::size_t Dim, typename FeSpace, bool IsTest>
FeExpressionGradFunc<Dim, FeSpace, IsTest> grad(
    const FeExpressionFunc<Dim, FeSpace, IsTest> &w) {
  return w;
}

//////////////////////////////////////////////////////////////////////////////

template <std::size_t Dim, typename E1, typename E2>
class FeExpressionInner
    : public FeExpressionBase<Dim, FeExpressionInner<Dim, E1, E2>> {
 public:
  static constexpr bool is_leaf = false;

  FeExpressionInner(E1 const &u, E2 const &v) : m_u(u), m_v(v) {}

  // TODO: handle case where different
  constexpr const auto &feSpace() const { return m_u.feSpace(); }

  decltype(auto) evaluate(const FeValues<Dim> &fe_values, std::size_t i,
                          std::size_t j, std::size_t q) const {
    return m_u.evaluate(fe_values, i, j, q)
        .dot(m_v.evaluate(fe_values, i, j, q));
  }

  constexpr UpdateFlags computeUpdateFlags() const {
    return UpdateFlags(m_u.computeUpdateFlags() | m_v.computeUpdateFlags());
  }
  constexpr std::size_t computeOrder() const {
    return m_u.computeOrder() + m_v.computeOrder();
  }

  decltype(auto) evaluatePoly(std::size_t i, std::size_t j) const {
    using ArrayType = std::decay_t<decltype(m_u.evaluatePoly(i, j))>;
    return ArrayType{m_u.evaluatePoly(i, j).array() *
                     m_v.evaluatePoly(i, j).array()};
  }

  decltype(auto) evaluatePolyCoef(const FeValues<Dim> &fe_values) const {
    using ArrayType = std::decay_t<decltype(m_u.evaluatePolyCoef(fe_values))>;
    return ArrayType{m_u.evaluatePolyCoef(fe_values).array() *
                     m_v.evaluatePolyCoef(fe_values).array()};
  }

  constexpr std::size_t strlen() const {
    return 8 + m_u.strlen() + m_v.strlen();
  }
  constexpr void strbuild(char *buffer) const {
    static constexpr std::string_view pre = "inner(";
    std::copy(std::begin(pre), std::end(pre), buffer);
    m_u.strbuild(buffer + pre.length());
    buffer[pre.length() + m_u.strlen()] = ',';
    m_v.strbuild(buffer + pre.length() + m_u.strlen() + 1);
    buffer[strlen() - 1] = ')';
  }

 protected:
  typename std::conditional_t<E1::is_leaf, const E1 &, const E1> m_u;
  typename std::conditional_t<E2::is_leaf, const E2 &, const E2> m_v;
};

template <std::size_t Dim, typename FeExpressionU, typename FeExpressionV>
FeExpressionInner<Dim, FeExpressionU, FeExpressionV> inner(
    const FeExpressionBase<Dim, FeExpressionU> &u,
    const FeExpressionBase<Dim, FeExpressionV> &v) {
  return FeExpressionInner<Dim, FeExpressionU, FeExpressionV>(
      *static_cast<const FeExpressionU *>(&u),
      *static_cast<const FeExpressionV *>(&v));
}

//////////////////////////////////////////////////////////////////////////////

// operator* operator+

}  // namespace fe
}  // namespace vulpes

#endif  // VULPES_FE_FE_EXPRESSION_HPP_
