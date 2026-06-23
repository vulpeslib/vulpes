// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2026 by the vulpes authors. This file is part of Vulpes.
//
// Vulpes is free software; you can redistribute it and/or modify it under the
// terms of the GNU General Public License as published by the Free Software
// Foundation, either version 3 of the License, or (at your option) any later
// version.
//
// Vulpes is distributed in the hope that it will be useful, but WITHOUT ANY
// WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR
// A PARTICULAR PURPOSE. See the GNU General Public License for more details.
//
// You should have received a copy of the GNU General Public License along with
// Vulpes. If not, see <http://www.gnu.org/licenses/>.
//
// ----------------------------------------------------------------------

// Author: Pedro Peixoto <ppeixoto@usp.br>

#pragma once

#include <cstdlib>
#include <string>

namespace vulpes {

// Returns the vulpes repository root directory.
// Priority: VULPES_ROOT env var (if set and non-empty), then the path baked
// in at CMake configure time via VULPES_SOURCE_DIR.
inline std::string getVulpesRoot() {
  const char* env = std::getenv("VULPES_ROOT");
  if (env && env[0] != '\0') {
    return std::string(env);
  }
#ifndef VULPES_SOURCE_DIR
#error \
    "VULPES_SOURCE_DIR is not defined -- configure via CMake (target_compile_definitions)"
#endif
  return std::string(VULPES_SOURCE_DIR);
}

}  // namespace vulpes
