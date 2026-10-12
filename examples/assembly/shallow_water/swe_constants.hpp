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

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_SWE_CONSTANTS_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_SWE_CONSTANTS_HPP_

#include <cstddef>
#include <cstdint>

namespace swe_constants {

// Mathematical
constexpr double pi = 3.14159265358979323846;

// Earth physical constants (WGS84 / standard values)
constexpr double earth_radius = 6371220.0;  // [m], mean radius
constexpr double earth_omega = 7.292e-5;    // [rad/s], rotation rate
constexpr double earth_g = 9.80616;         // [m/s^2], standard gravity

// Depth below which a per-point quantity that divides by h (e.g. potential
// vorticity) is treated as zero instead of amplifying round-off.
constexpr double depth_floor = 1e-12;

// Default output intervals [s]: diagnostics rows hourly, snapshots daily.
constexpr double default_diagnostics_interval = 3600.0;
constexpr double default_snapshot_interval = 86400.0;

// Declared order of non-polynomial reference functions (initial condition,
// exact solution) for DG order p.
constexpr std::size_t referenceFunctionOrder(std::size_t p) {
  return p + 3;
}

// Quadrature degree of the integral error norms against those functions.
constexpr uint32_t errorNormQuadratureDegree(std::size_t p) {
  return static_cast<uint32_t>(1 + 2 * referenceFunctionOrder(p));
}

}  // namespace swe_constants

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_SWE_CONSTANTS_HPP_
