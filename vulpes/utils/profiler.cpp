// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the vulpes authors.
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

#include "vulpes/utils/profiler.hpp"

#include <chrono>
#include <cstddef>
#include <string>
#include <unordered_map>

std::unordered_map<std::string, std::size_t> Profiler::time_map = {};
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
  start_times[label] = std::chrono::high_resolution_clock::now();
}

void Profiler::stop(const std::string& label) {
  auto end_time = std::chrono::high_resolution_clock::now();
  auto start_time = start_times[label];
  auto duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
                      end_time - start_time)
                      .count();
  time_map[label] += duration;
}

void Profiler::startInterval(const std::string& label) {
  start_time_intervals[label].push_back(
      std::chrono::high_resolution_clock::now());
}

void Profiler::stopInterval(const std::string& label) {
  stop_time_intervals[label].push_back(
      std::chrono::high_resolution_clock::now());
}

void Profiler::print() {
  // merge the Profiler::time_map and the starts and stops timings
  decltype(Profiler::time_map) all_times_map = Profiler::time_map;
  for (const auto& [label, time_starts] : Profiler::start_time_intervals) {
    const auto time_ends = Profiler::stop_time_intervals[label];
    const auto n = std::min(time_ends.size(), time_starts.size());
    for (std::size_t i = 0; i < n; ++i) {
      all_times_map[label] +=
          std::chrono::duration_cast<std::chrono::nanoseconds>(
              time_ends[i] - time_starts[i])
              .count();
    }
  }

  std::cout << "Profiler results (in milliseconds):\n";

  // Find the longest label for proper alignment
  size_t maxLabelLength = 0;
  for (const auto& entry : all_times_map) {
    maxLabelLength = std::max(maxLabelLength, entry.first.length());
  }

  // Create a vector of entries for sorting
  std::vector<std::pair<std::string, std::size_t>> sorted_entries(
      all_times_map.begin(), all_times_map.end());

  // Sort by time in decreasing order
  std::sort(
      sorted_entries.begin(), sorted_entries.end(),
      [](const auto& a, const auto& b) { return a.second > b.second; });

  // Find the maximum width needed for time values with fixed precision
  size_t maxTimeWidth = 0;
  std::ostringstream oss;
  for (const auto& entry : sorted_entries) {
    oss.str("");
    oss << std::fixed << std::setprecision(3)
        << (static_cast<double>(entry.second) / 1e6);
    maxTimeWidth = std::max(maxTimeWidth, oss.str().length());
  }

  // Print table header with proper alignment
  std::cout << std::left << std::setw(maxLabelLength + 2) << "Label"
            << "| Time (ms)" << std::endl;

  // Print separator line
  std::cout << std::string(maxLabelLength + 2, '-') << "+"
            << std::string(maxTimeWidth + 2, '-') << std::endl;

  // Print each entry with aligned times
  for (const auto& entry : sorted_entries) {
    double time_ms = static_cast<double>(entry.second) / 1e6;

    std::cout << std::left << std::setw(maxLabelLength + 2) << entry.first
              << "| " << std::right << std::setw(maxTimeWidth) << std::fixed
              << std::setprecision(3) << time_ms << std::endl;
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

size_t Profiler::getDuration(const std::string& label){

  auto time = Profiler::time_map.at(label);
  return time;

}


#endif
