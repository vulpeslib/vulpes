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

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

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
    // Accumulate the duration for the label
    auto& [total_duration, count] = Profiler::time_map[label];
    total_duration += duration;
    count += 1;
  }

  // Static method to print the accumulated times for all labels
  static void print() {
    std::cout << "Profiler results (in milliseconds):\n";

    // Calculate alignment widths
    size_t max_label_len = 0;
    for (const auto& entry : time_map) {
      max_label_len = std::max(max_label_len, entry.first.length());
    }

    // Sort entries by total time
    std::vector<std::pair<std::string, std::pair<std::size_t, std::size_t>>>
        sorted_entries(time_map.begin(), time_map.end());

    std::sort(
        sorted_entries.begin(), sorted_entries.end(),
        [](const auto& a, const auto& b) {
          return a.second.first > b.second.first;
        });

    // Determine max time width for formatting
    size_t max_time_width = 0;
    std::ostringstream oss;
    for (const auto& entry : sorted_entries) {
      oss.str("");
      oss << std::fixed << std::setprecision(3)
          << (static_cast<double>(entry.second.first) / 1e6);
      max_time_width = std::max(max_time_width, oss.str().length());
    }

    // Header
    std::cout << std::left << std::setw(max_label_len + 2) << "Label"
              << "| " << std::right << std::setw(max_time_width) << "Time (ms)"
              << " | Count" << std::endl;

    std::cout << std::string(max_label_len + 2, '-') << "+"
              << std::string(max_time_width + 2, '-') << "+"
              << "--------" << std::endl;

    // Entries
    for (const auto& entry : sorted_entries) {
      double time_ms = static_cast<double>(entry.second.first) / 1e6;
      std::cout << std::left << std::setw(max_label_len + 2) << entry.first
                << "| " << std::right << std::setw(max_time_width) << std::fixed
                << std::setprecision(3) << time_ms << " | "
                << entry.second.second << std::endl;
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
  using TimeCounter = std::pair<std::size_t, std::size_t>;
  static std::unordered_map<std::string, TimeCounter> time_map;
  static std::unordered_map<std::string, time_point> start_times;
};

#endif  // VULPES_UTILS_PROFILER_HPP_
