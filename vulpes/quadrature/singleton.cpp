// ------------------------------------------------------------------------------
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
// ------------------------------------------------------------------------------

// Author: Matteo Caldana <matteo.caldana@polimi.it>

#include <array>
#include <concepts>
#include <iostream>
#include <vector>

template <typename Derived,
          size_t Dim,
          size_t Order,
          typename FloatSrc,
          std::floating_point FloatDst>
class S {
 public:
  static S& getInstance() {
    // Guaranteed to be destroyed. Instantiated on first use.
    static S instance;
    return instance;
  }

  using Point = std::array<FloatDts, Dim>;
  // const std::vector<Point<dim>> &getPoints() const {
  // const std::vector<FloatDts> &getWeigths() const {

  void interface() { implementation(); }

 private:
  S() {}

  void implementation() { static_cast<Derived*>(this)->implementation(); }

 public:
  S(S const&) = delete;
  void operator=(S const&) = delete;
};

template <size_t Dim,
          size_t Order,
          typename FloatSrc,
          std::floating_point FloatDst>
class SImpl
    : public S<SImpl<Dim, FloatSrc, FloatDst>, Dim, Order, FloatSrc, FloatDst> {
 public:
  void implementation() { std::cout << "Implementation" << std::endl; }
};

int main() {
  auto& s = SImpl<3, float, double>::getInstance();
  s.interface();
  return 0;
}