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

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_PHYSICS_INTERFACES_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_PHYSICS_INTERFACES_HPP_

#include <concepts>

#include <Eigen/Core>

#include "vulpes/la/vector.hpp"

template <typename PhysicsType>
concept PhysicsAssemblyModel = requires(const PhysicsType& physics) {
  physics.velocityAtPoint(Eigen::Vector<double, 2>{});
  physics.velocityExpression();
};

template <typename PhysicsType>
concept PhysicsTimeModel =
    PhysicsAssemblyModel<PhysicsType> && requires(
        const PhysicsType& physics,
        double t,
        const Eigen::Vector<double, 2>& pt,
        vulpes::la::Vector& f) {
      physics.initialCondition();
      physics.exactSolutionAtTime(t);
      physics.initialStateAtPoint(pt);
      physics.exactStateAtPoint(pt, t);
      physics.force(t, f);
    };

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_PHYSICS_INTERFACES_HPP_
