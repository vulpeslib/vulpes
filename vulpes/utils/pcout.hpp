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

// Author: Nicola De March <nicola.demarch@polimi.it>

#ifndef VULPES_UTILS_PCOUT_HPP_
#define VULPES_UTILS_PCOUT_HPP_

#include <ios>
#include <iostream>

#include "vulpes/utils/mpi_wrappers.hpp"

namespace vulpes {
namespace utils {

/**
 * @brief Logging levels supported by pcout.
 */
enum class LogLevel { ERROR = 0, INFO = 1, DEBUG = 2 };

/**
 * @brief Parallel-aware output stream.
 *
 * pcout behaves like std::cout, but:
 *  - prints only on the MPI root rank (if MPI is initialized)
 *  - supports log levels (ERROR, INFO, DEBUG)
 *  - enables DEBUG output automatically in Debug builds
 */
class pcout_t {
 public:
  /**
   * @brief Construct a pcout object.
   *
   * @param os Output stream to wrap (std::cout by default).
   */
  explicit pcout_t(std::ostream& os = std::cout)
      : os_(&os),
        current_level_(defaultLogLevel()),
        msg_level_(LogLevel::INFO) {}

  /**
   * @brief Set the log level for the next `<<` only.
   *
   * Every `<<` resets the level to INFO, so a message at another level must
   * be passed in a single `<<`.
   */
  pcout_t& level(LogLevel lvl) {
    msg_level_ = lvl;
    return *this;
  }

  /**
   * @brief Generic stream output operator.
   */
  template <typename T>
  pcout_t& operator<<(const T& value) {
    if (shouldPrint()) {
      (*os_) << value;
    }
    resetMessageLevel();
    return *this;
  }

  /**
   * @brief Stream manipulators (e.g. std::endl, std::fixed).
   */
  pcout_t& operator<<(std::ostream& (*pf)(std::ostream&)) {
    if (shouldPrint()) {
      (*os_) << pf;
    }
    resetMessageLevel();
    return *this;
  }

  pcout_t& operator<<(std::ios& (*pf)(std::ios&)) {
    if (shouldPrint()) {
      (*os_) << pf;
    }
    resetMessageLevel();
    return *this;
  }

  pcout_t& operator<<(std::ios_base& (*pf)(std::ios_base&)) {
    if (shouldPrint()) {
      (*os_) << pf;
    }
    resetMessageLevel();
    return *this;
  }

  /**
   * @brief Explicitly flush the underlying stream.
   */
  void flush() {
    if (shouldPrint()) {
      os_->flush();
    }
  }

 private:
  /**
   * @brief Default log level depending on build type.
   *
   * DEBUG builds enable DEBUG logging, Release builds default to INFO.
   */
  static constexpr LogLevel defaultLogLevel() {
#ifdef VULPES_DEBUG
    return LogLevel::DEBUG;
#else
    return LogLevel::INFO;
#endif
  }

  /**
   * @brief Check whether the current message should be printed.
   */
  bool shouldPrint() const {
    const bool mpi_ok = !vulpes::mpi::isInitialized() || vulpes::mpi::root();

    return mpi_ok && msg_level_ <= current_level_;
  }

  /**
   * @brief Reset the message log level to INFO.
   *
   * Ensures that `pcout << ...` uses INFO by default.
   */
  void resetMessageLevel() { msg_level_ = LogLevel::INFO; }

  std::ostream* os_;
  LogLevel current_level_;
  LogLevel msg_level_;
};

// Global instance: vulpes::utils::pcout
inline pcout_t pcout;

}  // namespace utils
}  // namespace vulpes

// Global alias for convenience
inline vulpes::utils::pcout_t& pcout = vulpes::utils::pcout;
using vulpes::utils::LogLevel;
#endif  // VULPES_UTILS_PCOUT_HPP_
