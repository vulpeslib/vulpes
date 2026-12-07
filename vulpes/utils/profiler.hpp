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

#ifndef VULPES_UTILS_PROFILER_HPP_
#define VULPES_UTILS_PROFILER_HPP_

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

// NOLINTBEGIN
/**
 * @def PROFILE
 * @brief Time a single execution of `func` under the label `#func` using
 *        Profiler::start()/stop().
 */
#define PROFILE(func)       \
  do {                      \
    Profiler::start(#func); \
    func;                   \
    Profiler::stop(#func);  \
  } while (0)

/**
 * @def PROFILE_INTERVAL
 * @brief Time a single execution of `func` under the label `#func` using
 *        Profiler::startInterval()/stopInterval().
 */
#define PROFILE_INTERVAL(func)      \
  do {                              \
    Profiler::startInterval(#func); \
    func;                           \
    Profiler::stopInterval(#func);  \
  } while (0)
// NOLINTEND

/**
 * @class Profiler
 * @brief Collects high-resolution timing data for labeled code sections.
 *
 * When NPROFILE is not defined, start/stop calls record durations in
 * nanoseconds under a given label. Intervals support multiple start/stop
 * pairs to measure repeated events. Accumulated times can be printed or
 * cleared. A JSON dump method provides machine-readable output.
 */
class Profiler {
 public:
  /**
   * @brief Turn recording on or off (on by default), outside timed regions:
   * a stop() without its start() records a wrong time. When off, start/stop
   * with a literal label cost one branch.
   */
  static void setEnabled(bool enabled) { s_enabled = enabled; }

#ifndef NPROFILE
  /// @brief start(label) when recording is on.
  static void start(const char* label) {
    if (s_enabled) {
      start(std::string(label));
    }
  }
  /// @brief stop(label) when recording is on.
  static void stop(const char* label) {
    if (s_enabled) {
      stop(std::string(label));
    }
  }
  /// @brief startInterval(label) when recording is on.
  static void startInterval(const char* label) {
    if (s_enabled) {
      startInterval(std::string(label));
    }
  }
  /// @brief stopInterval(label) when recording is on.
  static void stopInterval(const char* label) {
    if (s_enabled) {
      stopInterval(std::string(label));
    }
  }

  /**
   * @brief Begin timing a single interval for the specified label.
   * @param label Unique identifier for the timed block.
   *
   * Records the current high-resolution clock time as the start point.
   * Subsequent stop(label) call will add the elapsed time (in ns)
   * to the cumulative total for this label.
   */
  static void start(const std::string& label);

  /**
   * @brief Mark the start of one interval among multiple for a label.
   * @param label Identifier grouping related intervals.
   *
   * Pushes the current high-resolution clock time onto a stack
   * associated with the label. Each push should correspond to a
   * matching stopInterval(label) to compute individual durations.
   */
  static void startInterval(const std::string& label);

  /**
   * @brief End timing a single interval for the specified label.
   * @param label Label previously used with start(label).
   *
   * Calculates the time difference between now and the last start(label)
   * call, then adds the duration (in ns) to the cumulative total.
   */
  static void stop(const std::string& label);

  /**
   * @brief End one interval among multiple for the specified label.
   * @param label Identifier matching a previous startInterval(label).
   *
   * Pushes the current time as the interval's end counterpart.
   */
  static void stopInterval(const std::string& label);

  /**
   * @brief Print accumulated timings for all labels in milliseconds.
   *
   * Outputs a table sorted by descending total time. Labels are left-
   * aligned, and times are right-aligned with three decimal places.
   */
  static void print();

  /**
   * @brief Remove all recorded timing data.
   */
  static void clear();

  /**
   * @brief Export collected profile data as a JSON object including interval
   * timestamps.
   * @return nlohmann::json JSON object mapping each label to its
   *         total duration and arrays of interval start/end timestamps.
   *
   * Structure:
   * {
   *   "label": {
   *     "total_ns": uint64,
   *     "interval_starts_ns": [uint64, ...],
   *     "interval_ends_ns":   [uint64, ...]
   *   },
   *   ...
   * }
   */
  static nlohmann::json dumpJson();

  /**
   * @brief Get the time elapsed for a certain label.
   */
  static size_t getDuration(const std::string& label);

#else
  // If NPROFILE is defined, these functions do nothing; the const char*
  // overloads keep a literal label from building a std::string
  static void start(const char*) {}
  static void stop(const char*) {}
  static void startInterval(const char*) {}
  static void stopInterval(const char*) {}
  static void start(const std::string&) {}
  static void stop(const std::string&) {}
  static void startInterval(const std::string&) {}
  static void stopInterval(const std::string&) {}
  static void print() {}
  static void clear() {}
  static nlohmann::json dumpJson() { return {}; }
  static size_t getDuration(const std::string&) { return -1; };

#endif

  inline static bool s_enabled = true;

  using time_point = std::chrono::high_resolution_clock::time_point;
  using TimeCounter = std::pair<std::size_t, std::size_t>;
  /// Cumulative {total_duration_ns, call_count} recorded per label via
  /// start()/stop().
  static std::unordered_map<std::string, TimeCounter> time_map;
  /// Pending start time recorded per label via start(), consumed by stop().
  static std::unordered_map<std::string, time_point> start_times;

  /// Interval end timestamps recorded per label via stopInterval().
  static std::unordered_map<std::string, std::vector<time_point>>
      stop_time_intervals;
  /// Interval start timestamps recorded per label via startInterval().
  static std::unordered_map<std::string, std::vector<time_point>>
      start_time_intervals;
};

#endif  // VULPES_UTILS_PROFILER_HPP_
