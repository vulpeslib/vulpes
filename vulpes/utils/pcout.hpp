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

// Author: Nicola De March <nicola.demarch@polimi.it>

#ifndef VULPES_UTILS_PCOUT_HPP_
#define VULPES_UTILS_PCOUT_HPP_

#include <iostream>
#include <ios>

#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace utils {

class pcout_t {
 public:
  pcout_t(std::ostream& os = std::cout) : os_(&os) {}

  template <typename T>
  pcout_t& operator<<(const T& value) {
    if (shouldPrint()) (*os_) << value;
    return *this;
  }

  // manipulators like std::endl
  pcout_t& operator<<(std::ostream& (*pf)(std::ostream&)) {
    if (shouldPrint()) (*os_) << pf;
    return *this;
  }
  pcout_t& operator<<(std::ios& (*pf)(std::ios&)) {
    if (shouldPrint()) (*os_) << pf;
    return *this;
  }
  pcout_t& operator<<(std::ios_base& (*pf)(std::ios_base&)) {
    if (shouldPrint()) (*os_) << pf;
    return *this;
  }

  // explicit flush
  void flush() {
    if (shouldPrint()) os_->flush();
  }

 private:
  inline bool shouldPrint() const {
    return (vulpes::mpi::isInitialized() ? vulpes::mpi::root() : true);
  }

  std::ostream* os_;
};

// Global instance, use as: vulpes::utils::pcout << "message" << std::endl;
inline pcout_t pcout;

}  // namespace utils
}  // namespace vulpes

// Convenience: bring `pcout` into the global namespace so user code can
// write `pcout << "..."` after including this header. If you prefer to
// avoid polluting the global namespace, omit the include and use
// `using vulpes::utils::pcout;` in your translation unit instead.
inline vulpes::utils::pcout_t& pcout = vulpes::utils::pcout;

#endif  // VULPES_UTILS_PCOUT_HPP_
