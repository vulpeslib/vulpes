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

#include "vulpes/utils/profiler.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

std::unordered_map<std::string, std::pair<std::size_t, std::size_t>>
    Profiler::time_map = {};
std::unordered_map<std::string, std::chrono::high_resolution_clock::time_point>
    Profiler::start_times = {};

std::unordered_map<
    std::string,
    std::vector<std::chrono::high_resolution_clock::time_point>>
    Profiler::stop_time_intervals = {};
std::unordered_map<
    std::string,
    std::vector<std::chrono::high_resolution_clock::time_point>>
    Profiler::start_time_intervals = {};

#ifndef NPROFILE

void Profiler::start(const std::string& label) {
  if (!s_enabled) {
    return;
  }
  start_times[label] = std::chrono::high_resolution_clock::now();
}

void Profiler::stop(const std::string& label) {
  if (!s_enabled) {
    return;
  }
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

void Profiler::startInterval(const std::string& label) {
  if (!s_enabled) {
    return;
  }
  start_time_intervals[label].push_back(
      std::chrono::high_resolution_clock::now());
}

void Profiler::stopInterval(const std::string& label) {
  if (!s_enabled) {
    return;
  }
  stop_time_intervals[label].push_back(
      std::chrono::high_resolution_clock::now());
}

void Profiler::print() {
  // merge the Profiler::time_map and the starts and stops timings
  decltype(Profiler::time_map) all_times_map = Profiler::time_map;
  for (const auto& [label, time_starts] : Profiler::start_time_intervals) {
    const auto time_ends = Profiler::stop_time_intervals[label];
    const auto n = std::min(time_ends.size(), time_starts.size());
    auto& [total_duration, count] = all_times_map[label];
    count = n;
    for (std::size_t i = 0; i < n; ++i) {
      total_duration += std::chrono::duration_cast<std::chrono::nanoseconds>(
                            time_ends[i] - time_starts[i])
                            .count();
    }
  }

  std::cout << "Profiler results (in milliseconds):\n";

  // Find the longest label for proper alignment
  size_t max_label_length = 0;
  for (const auto& entry : all_times_map) {
    max_label_length = std::max(max_label_length, entry.first.length());
  }

  // Sort entries by total time
  std::vector<std::pair<std::string, std::pair<std::size_t, std::size_t>>>
      sorted_entries(all_times_map.begin(), all_times_map.end());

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
  std::cout << std::left << std::setw(max_label_length + 2) << "Label"
            << "| " << std::right << std::setw(max_time_width) << "Time (ms)"
            << " | Count" << std::endl;

  std::cout << std::string(max_label_length + 2, '-') << "+"
            << std::string(max_time_width + 2, '-') << "+"
            << "--------" << std::endl;

  // Print each entry with aligned times
  for (const auto& entry : sorted_entries) {
    double time_ms = static_cast<double>(entry.second.first) / 1e6;
    std::cout << std::left << std::setw(max_label_length + 2) << entry.first
              << "| " << std::right << std::setw(max_time_width) << std::fixed
              << std::setprecision(3) << time_ms << " | " << entry.second.second
              << std::endl;
  }
}

void Profiler::clear() {
  time_map.clear();
  start_time_intervals.clear();
  stop_time_intervals.clear();
}

nlohmann::json Profiler::dumpJson() {
  using time_point = std::chrono::high_resolution_clock::time_point;
  auto to_ns = [](const time_point& t) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            t.time_since_epoch())
            .count());
  };
  nlohmann::json j;
  for (const auto& [label, duration] : Profiler::time_map) {
    auto& obj = j[label];
    obj["total_ns"] = duration;
  }
  for (const auto& [label, t_pts] : Profiler::start_time_intervals) {
    auto& obj = j[label];
    for (const auto& t : t_pts) {
      obj["interval_starts_ns"].push_back(to_ns(t));
    }
  }
  for (const auto& [label, t_pts] : Profiler::stop_time_intervals) {
    auto& obj = j[label];
    for (const auto& t : t_pts) {
      obj["interval_stops_ns"].push_back(to_ns(t));
    }
  }
  return j;
}

size_t Profiler::getDuration(const std::string& label) {
  auto time = Profiler::time_map.at(label);
  return time.first;
}

#endif
