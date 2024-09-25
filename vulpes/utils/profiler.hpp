#pragma once

#include <unordered_map>
#include <string>
#include <chrono>
#include <iostream>

static std::unordered_map<std::string, long long> time_map;
static std::unordered_map<std::string,
                          std::chrono::high_resolution_clock::time_point>
    start_times;

class Profiler {
 public:
#ifndef NPROFILE
  // Static method to start profiling a block of code
  static void start(const std::string& label) {
    start_times[label] = std::chrono::high_resolution_clock::now();
  }

  // Static method to stop profiling and record the elapsed time
  static void stop(const std::string& label) {
    auto end_time = std::chrono::high_resolution_clock::now();
    auto start_time = start_times[label];
    long long duration = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             end_time - start_time)
                             .count();
    time_map[label] += duration;  // Accumulate the duration for the label
  }

  // Static method to print the accumulated times for all labels
  static void print() {
    std::cout << "Profiler results (in milliseconds):\n";
    for (const auto& entry : time_map) {
      std::cout << "Label: " << entry.first << ", Time: " << entry.second / 1e6
                << " ms\n";
    }
  }

#else
  // If DISABLE_PROFILER is defined, these functions do nothing
  static void start(const std::string&) {}
  static void stop(const std::string&) {}
  static void print() {}
#endif
};