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

#ifndef VULPES_UTILS_PROFILER_HPP_
#define VULPES_UTILS_PROFILER_HPP_

#include <chrono>
#include <cstddef>
#include <iostream>
#include <string>
#include <unordered_map>

// NOLINTBEGIN
#define PROFILE(func)       \
  do {                      \
    Profiler::start(#func); \
    func;                   \
    Profiler::stop(#func);  \
  } while (0)
// NOLINTEND

class Profiler {
 public:
#ifndef NPROFILE
  // Static method to start profiling a block of code
  static void start(const std::string& label) {
    Profiler::start_times[label] = std::chrono::high_resolution_clock::now();
  }

  // Static method to stop profiling and record the elapsed time
  static void stop(const std::string& label) {
    const auto end_time = std::chrono::high_resolution_clock::now();
    const auto start_time = Profiler::start_times[label];
    const std::size_t duration =
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            end_time - start_time)
            .count();
    Profiler::time_map[label] +=
        duration;  // Accumulate the duration for the label
  }

  // Static method to print the accumulated times for all labels
  static void print() {
    std::cout << "Profiler results (in milliseconds):\n";
    for (const auto& entry : Profiler::time_map) {
      std::cout << "Label: " << entry.first
                << ", Time: " << static_cast<double>(entry.second) / 1e6
                << " ms\n";
    }
  }

  static void clear() { Profiler::time_map.clear(); }

#else
  // If DISABLE_PROFILER is defined, these functions do nothing
  static void start(const std::string&) {}
  static void stop(const std::string&) {}
  static void print() {}
  static void clear() {}
#endif

  using time_point = std::chrono::high_resolution_clock::time_point;
  static std::unordered_map<std::string, std::size_t> time_map;
  static std::unordered_map<std::string, time_point> start_times;
};

#endif  // VULPES_UTILS_PROFILER_HPP_
