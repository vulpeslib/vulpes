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

// Author: Pedro Peixoto <ppeixoto@usp.br>

// Profiler::setEnabled: switched off, timers and intervals record nothing;
// switched on again, they record.

#include <gtest/gtest.h>

#include "vulpes/utils/profiler.hpp"

TEST(Profiler, SetEnabled) {
#ifdef NPROFILE
  GTEST_SKIP() << "profiler compiled out (NPROFILE)";
#else
  Profiler::clear();
  Profiler::setEnabled(false);
  Profiler::start("off");
  Profiler::stop("off");
  Profiler::startInterval("off");
  Profiler::stopInterval("off");
  EXPECT_EQ(Profiler::time_map.count("off"), 0u);
  EXPECT_EQ(Profiler::start_time_intervals.count("off"), 0u);

  Profiler::setEnabled(true);
  Profiler::start("on");
  Profiler::stop("on");
  Profiler::startInterval("on");
  Profiler::stopInterval("on");
  ASSERT_EQ(Profiler::time_map.count("on"), 1u);
  EXPECT_EQ(Profiler::time_map.at("on").second, 1u);
  EXPECT_EQ(Profiler::start_time_intervals.at("on").size(), 1u);
  Profiler::clear();
#endif
}
