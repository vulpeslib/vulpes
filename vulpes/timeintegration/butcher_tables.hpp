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

#ifndef VULPES_TIMEINTEGRATION_BUTCHER_TABLES_HPP_
#define VULPES_TIMEINTEGRATION_BUTCHER_TABLES_HPP_

#include <array>
#include <cmath>
#include <numeric>

namespace vulpes {
namespace timeintegration {

namespace internal {
template <typename T>
constexpr bool checkButcherTable(const T& t) {
  const double b_sum = std::accumulate(t.b.begin(), t.b.end(), 0.0);
  const bool b_sum_1 = (std::abs(b_sum - 1.) < 1e-14);
  if (!b_sum_1) {
    return false;
  }
  for (std::size_t i = 0; i < T::n_stages; ++i) {
    const auto Arow = std::accumulate(t.A[i].begin(), t.A[i].end(), 0.0);
    const bool A_row_sum_c = (std::abs(Arow - t.c[i]) < 1e-14);
    if (!A_row_sum_c) {
      return false;
    }
  }
  return true;
}

template <typename T, std::size_t N>
constexpr std::array<T, N + 1> padStartArray(const std::array<T, N>& input) {
  std::array<T, N + 1> result{};
  for (std::size_t i = 0; i < N; ++i) {
    result[i + 1] = input[i];
  }
  return result;
}

template <typename T, std::size_t N>
constexpr std::array<T, N + 1> padEndArray(const std::array<T, N>& input) {
  std::array<T, N + 1> result{};
  for (std::size_t i = 0; i < N; ++i) {
    result[i] = input[i];
  }
  return result;
}

template <typename T, std::size_t N>
constexpr std::array<std::array<T, N + 1>, N + 1> padTopLeftMat(
    const std::array<std::array<T, N>, N>& input) {
  std::array<std::array<T, N + 1>, N + 1> result{};
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      result[i + 1][j + 1] = input[i][j];
    }
  }
  return result;
}

template <typename T, std::size_t N>
constexpr std::array<std::array<T, N + 1>, N + 1> padTopRightMat(
    const std::array<std::array<T, N>, N>& input) {
  std::array<std::array<T, N + 1>, N + 1> result{};
  for (std::size_t i = 0; i < N; ++i) {
    for (std::size_t j = 0; j < N; ++j) {
      result[i + 1][j] = input[i][j];
    }
  }
  return result;
}

template <typename ButcherTableType>
constexpr bool checkFSAL() {
  return (ButcherTableType::c.back() == 1.0) &&
         (ButcherTableType::A.back() == ButcherTableType::b);
}

}  // namespace internal

template <std::size_t S>
struct ButcherTable {
  using ArrayType = std::array<double, S>;
  using MatrixType = std::array<std::array<double, S>, S>;
  static inline constexpr std::size_t n_stages = S;
  static inline constexpr MatrixType A = {};
  static inline constexpr ArrayType b = {};
  static inline constexpr ArrayType c = {};
};

template <std::size_t S>
struct ButcherTableIMEX {
  static inline constexpr std::size_t n_stages = S;
  using ArrayType = ButcherTable<S>::ArrayType;
  using MatrixType = ButcherTable<S>::MatrixType;
  static inline constexpr bool has_implicit_part = false;
  static inline constexpr bool has_explicit_part = false;
  static inline constexpr MatrixType A_ex = {};
  static inline constexpr ArrayType b_ex = {};
  static inline constexpr MatrixType A_im = {};
  static inline constexpr ArrayType b_im = {};
  static inline constexpr ArrayType c = {};
};

struct ForwardEuler : ButcherTable<1> {
  static inline constexpr MatrixType A = {{0}};
  static inline constexpr ArrayType b = {1};
  static inline constexpr ArrayType c = {0};
};

struct BackwardEuler : ButcherTable<1> {
  static inline constexpr MatrixType A = {{1}};
  static inline constexpr ArrayType b = {1};
  static inline constexpr ArrayType c = {1};
};

struct MidPoint : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {0.5, 0.}}};
  static inline constexpr ArrayType b = {0, 1.};
  static inline constexpr ArrayType c = {0, 0.5};
};

struct Heun : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {1., 0.}}};
  static inline constexpr ArrayType b = {0.5, 0.5};
  static inline constexpr ArrayType c = {0, 1.0};
};

struct RalstonOrder2 : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {2. / 3., 0.}}};
  static inline constexpr ArrayType b = {0.25, 0.75};
  static inline constexpr ArrayType c = {0, 2. / 3};
};

struct CrankNicolson : ButcherTable<2> {
  static inline constexpr MatrixType A = {{{0, 0}, {.5, .5}}};
  static inline constexpr ArrayType b = {.5, .5};
  static inline constexpr ArrayType c = {0, 1.};
};

struct RalstonOrder3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {0.5, 0, 0}, {0, 0.75, 0}}};
  static inline constexpr ArrayType b = {2. / 9., 1. / 3., 4. / 9.};
  static inline constexpr ArrayType c = {0, .5, .75};
};

struct SSPRK3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {1., 0, 0}, {0.25, 0.25, 0}}};
  static inline constexpr ArrayType b = {1. / 6., 1. / 6., 2. / 3.};
  static inline constexpr ArrayType c = {0, 1., .5};
};

struct RK4 : ButcherTable<4> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0, 0}, {0.5, 0, 0, 0}, {0, 0.5, 0, 0}, {0, 0, 1., 0}}};
  static inline constexpr ArrayType b = {1. / 6., 1. / 3., 1. / 3., 1. / 6.};
  static inline constexpr ArrayType c = {0, 0.5, 0.5, 1.0};
};

struct LobattoIIIC : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {.25, .25, 0}, {0.0, 1.0, 0.0}}};
  static inline constexpr ArrayType b = {1. / 6., 4. / 6., 1. / 6.};
  static inline constexpr ArrayType c = {0, 0.5, 1.0};
};

// Diagonally Implicit Runge-Kutta Methods for Ordinary Differential Equations.
// A Review. Christopher A. Kennedy, Mark H. Carpenter
// https://ntrs.nasa.gov/api/citations/20160005923/downloads/20160005923.pdf
struct CeschinoKunzmann3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0}, {.25, .25, 0}, {1. / 6., 4. / 6., 1. / 6.}}};
  static inline constexpr ArrayType b = {1. / 6., 4. / 6., 1. / 6.};
  static inline constexpr ArrayType c = {0, 0.5, 1.0};
};

struct CeschinoKunzmann4 : ButcherTable<4> {
  static inline constexpr MatrixType A = {
      {{0, 0, 0, 0},
       {1. / 6., 1. / 6., 0, 0},
       {1. / 12., 0.5, 1. / 12., 0},
       {1. / 8., 3. / 8., 3. / 8., 1. / 8.}}};
  static inline constexpr ArrayType b = {1. / 8., 3. / 8., 3. / 8., 1. / 8.};
  static inline constexpr ArrayType c = {0, 1. / 3., 2. / 3., 1.0};
};

struct Miller3 : ButcherTable<3> {
  static inline constexpr MatrixType A = {
      {{1, 0, 0}, {-1. / 12., 5. / 12., 0}, {0, 0.75, 0.25}}};
  static inline constexpr ArrayType b = {0.0, 0.75, 0.25};
  static inline constexpr ArrayType c = {1., 1. / 3., 1.0};
};

// Analysis and implementation of TR-BDF2
// M.E. Hosea a, L.F. Shampine
struct TRBDF2 : ButcherTable<3> {
  static inline constexpr double gamma = 0.58578643762690495124;
  static inline constexpr double d = 0.29289321881345247562;
  static inline constexpr double w = 0.3535533905932737622;
  static inline constexpr MatrixType A = {{{0, 0, 0}, {d, d, 0}, {w, w, d}}};
  static inline constexpr ArrayType b = {w, w, d};
  static inline constexpr ArrayType c = {0.0, gamma, 1.0};
};

struct LstableDIRK : ButcherTable<4> {
  static inline constexpr MatrixType A = {
      {{0.5, 0, 0, 0},
       {1. / 6., 1. / 2., 0, 0},
       {-0.5, 0.5, 0.5, 0.0},
       {1.5, -1.5, 0.5, 0.5}}};
  static inline constexpr ArrayType b = {1.5, -1.5, 0.5, 0.5};
  static inline constexpr ArrayType c = {0.5, 2. / 3., 0.5, 1.};
};

static_assert(internal::checkButcherTable(ForwardEuler{}));
static_assert(internal::checkButcherTable(BackwardEuler{}));
static_assert(internal::checkButcherTable(MidPoint{}));
static_assert(internal::checkButcherTable(Heun{}));
static_assert(internal::checkButcherTable(RalstonOrder2{}));
static_assert(internal::checkButcherTable(CrankNicolson{}));
static_assert(internal::checkButcherTable(RalstonOrder3{}));
static_assert(internal::checkButcherTable(SSPRK3{}));
static_assert(internal::checkButcherTable(RK4{}));
static_assert(internal::checkButcherTable(LobattoIIIC{}));
static_assert(internal::checkButcherTable(CeschinoKunzmann3{}));
static_assert(internal::checkButcherTable(CeschinoKunzmann4{}));
static_assert(internal::checkButcherTable(Miller3{}));
static_assert(internal::checkButcherTable(TRBDF2{}));
static_assert(internal::checkButcherTable(LstableDIRK{}));

template <typename PlainButcher>
struct ExplicitButcherIMEX : ButcherTableIMEX<PlainButcher::n_stages> {
  static inline constexpr std::size_t n_stages = PlainButcher::n_stages;
  using ArrayType = ButcherTable<n_stages>::ArrayType;
  using MatrixType = ButcherTable<n_stages>::MatrixType;
  static inline constexpr bool has_explicit_part = true;
  static inline constexpr MatrixType A_ex = PlainButcher::A;
  static inline constexpr ArrayType b_ex = PlainButcher::b;
  static inline constexpr ArrayType c = PlainButcher::c;
};

template <typename PlainButcher>
struct ImplicitButcherIMEX : ButcherTableIMEX<PlainButcher::n_stages + 1> {
  static inline constexpr std::size_t n_stages = PlainButcher::n_stages + 1;
  using ArrayType = ButcherTable<n_stages>::ArrayType;
  using MatrixType = ButcherTable<n_stages>::MatrixType;
  static inline constexpr bool has_implicit_part = true;
  static inline constexpr MatrixType A_im =
      internal::padTopLeftMat(PlainButcher::A);
  static inline constexpr ArrayType b_im =
      internal::padStartArray(PlainButcher::b);
  static inline constexpr ArrayType c =
      internal::padStartArray(PlainButcher::c);
};

struct ForwardEulerIMEX : ExplicitButcherIMEX<ForwardEuler> {};
struct HeunIMEX : ExplicitButcherIMEX<Heun> {};
struct SSPRK3IMEX : ExplicitButcherIMEX<SSPRK3> {};
struct RK4IMEX : ExplicitButcherIMEX<RK4> {};

struct BackwardEulerIMEX : ImplicitButcherIMEX<BackwardEuler> {};
struct CrankNicolsonIMEX : ImplicitButcherIMEX<CrankNicolson> {};
struct LobattoIIICIMEX : ImplicitButcherIMEX<LobattoIIIC> {};
struct CeschinoKunzmann3IMEX : ImplicitButcherIMEX<CeschinoKunzmann3> {};
struct CeschinoKunzmann4IMEX : ImplicitButcherIMEX<CeschinoKunzmann4> {};
struct Miller3IMEX : ImplicitButcherIMEX<Miller3> {};
struct LstableDIRKIMEX : ImplicitButcherIMEX<LstableDIRK> {};
struct TRBDF2IMEX : ImplicitButcherIMEX<TRBDF2> {};

struct ForwardBackwardEulerIMEX : ButcherTableIMEX<2> {
  static inline constexpr std::size_t n_stages = 2;
  using ArrayType = ButcherTable<n_stages>::ArrayType;
  using MatrixType = ButcherTable<n_stages>::MatrixType;
  static inline constexpr bool has_implicit_part = true;
  static inline constexpr bool has_explicit_part = true;
  static inline constexpr MatrixType A_ex =
      internal::padTopRightMat(ForwardEuler::A);
  static inline constexpr ArrayType b_ex =
      internal::padEndArray(ForwardEuler::b);
  static inline constexpr MatrixType A_im =
      internal::padTopLeftMat(BackwardEuler::A);
  static inline constexpr ArrayType b_im =
      internal::padStartArray(BackwardEuler::b);
  static inline constexpr ArrayType c =
      internal::padStartArray(ForwardEuler::c);
};

struct ImplicitExplicitMidpointIMEX : ButcherTableIMEX<2> {
  static inline constexpr std::size_t n_stages = 2;
  using ArrayType = ButcherTable<n_stages>::ArrayType;
  using MatrixType = ButcherTable<n_stages>::MatrixType;
  static inline constexpr bool has_implicit_part = true;
  static inline constexpr bool has_explicit_part = true;
  static inline constexpr MatrixType A_ex = {{{0, 0}, {0.5, 0.}}};
  static inline constexpr ArrayType b_ex = {0, 1.};
  static inline constexpr MatrixType A_im = {{{0, 0}, {0., 0.5}}};
  static inline constexpr ArrayType b_im = {0, 1.};
  static inline constexpr ArrayType c = {0.0, 0.5};
};

struct AscherRuuthSpiteriLstable4IMEX : ButcherTableIMEX<5> {
  static inline constexpr std::size_t n_stages = 5;
  using ArrayType = ButcherTable<n_stages>::ArrayType;
  using MatrixType = ButcherTable<n_stages>::MatrixType;
  static inline constexpr bool has_implicit_part = true;
  static inline constexpr bool has_explicit_part = true;
  static inline constexpr MatrixType A_ex = {
      {{0, 0, 0, 0, 0},
       {0.5, 0, 0, 0, 0},
       {11. / 18, 1. / 18., 0, 0, 0},
       {5. / 6., -5. / 6., 0.5, 0, 0},
       {0.25, 7. / 4., 3. / 4., -7. / 4., 0}}};
  static inline constexpr ArrayType b_ex = {
      0.25, 7. / 4., 3. / 4., -7. / 4., 0};
  static inline constexpr MatrixType A_im =
      internal::padTopLeftMat(ButcherTable<n_stages - 1>::MatrixType{
          {{0.5, 0, 0, 0},
           {1. / 6., 0.5, 0, 0},
           {-0.5, 0.5, 0.5, 0},
           {1.5, -1.5, 0.5, 0.5}}});
  static inline constexpr ArrayType b_im = {0.0, 1.5, -1.5, 0.5, 0.5};
  static inline constexpr ArrayType c = {0, 0.5, 2. / 3., 0.5, 1.};
};

}  // namespace timeintegration
}  // namespace vulpes

#endif  // VULPES_TIMEINTEGRATION_BUTCHER_TABLES_HPP_
