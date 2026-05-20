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

#ifndef VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_PHYSICS_UTILITIES_HPP_
#define VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_PHYSICS_UTILITIES_HPP_

#include <concepts>

#include <Eigen/Core>

#include "examples/assembly/shallow_water/runtime_utilities.hpp"

namespace utilities {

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

template <std::size_t NFields, typename StateType>
inline real_t extractStateComponent(
    const StateType& state,
    std::size_t component) {
  if constexpr (NFields == 1) {
    (void)component;
    return state;
  } else {
    return state[static_cast<Eigen::Index>(component)];
  }
}

template <std::size_t NFields, typename PhysicsType>
inline vulpes::fe::FeExpressionFunctionWrapper<dim> makeComponentExpression(
    const PhysicsType& physics,
    real_t time,
    bool initial,
    std::size_t component) {
  static_assert(
      PhysicsTimeModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsTimeModel interface");

  using FuncT = typename vulpes::fe::FeExpressionFunctionWrapper<dim>::FuncT;
  FuncT wrapper = [&physics, time, initial, component](
                      const Eigen::Vector<real_t, dim>& pt) {
    const auto state =
        initial ? physics.initialStateAtPoint(pt)
                : physics.exactStateAtPoint(pt, time);
    return extractStateComponent<NFields>(state, component);
  };
  return vulpes::fe::FeExpressionFunctionWrapper<dim>(wrapper, 0);
}

template <std::size_t NFields, typename PhysicsType>
inline vulpes::la::Vector projectStateFromPhysics(
    shallow_water_example::DGAssembly<NFields>& dg_assembly,
    const PhysicsType& physics,
    real_t time,
    bool initial) {
  static_assert(
      PhysicsTimeModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsTimeModel interface");

  // Build the FE state vector from physics expressions.
  // initial=true  -> project initial condition
  // initial=false -> project exact solution at the requested time
  if constexpr (NFields == 1) {
    // Scalar case: direct projection is already in the expected layout.
    if (initial) {
      const auto& state_expr = physics.initialCondition();
      return dg_assembly.projectExpression(state_expr);
    }
    auto state_expr = physics.exactSolutionAtTime(time);
    return dg_assembly.projectExpression(state_expr);
  } else {
    auto& dof_handler = dg_assembly.getContext().dof_handler;
    // Multi-field case: final state uses PETSc blocked storage
    // (u0, u1, ..., u_{NFields-1}) per scalar dof id.
    vulpes::la::Vector out(dof_handler, NFields);

    // Project each component independently as a scalar FE field.
    std::vector<vulpes::la::Vector> comps;
    comps.reserve(NFields);
    for (std::size_t f = 0; f < NFields; ++f) {
      const auto expr =
          makeComponentExpression<NFields>(physics, time, initial, f);
      comps.push_back(dg_assembly.projectExpression(expr));
    }

    const auto range = comps[0].getOwnershipRange();

    // Repack scalar component vectors into one blocked vector.
    std::vector<PetscScalar> values(NFields, 0.0);
    for (PetscInt gid = range[0]; gid < range[1]; ++gid) {
      const PetscInt lid = gid - range[0];
      for (std::size_t f = 0; f < NFields; ++f) {
        values[f] = comps[f].toEigenMap()[lid];
      }
      out.insertValuesBlocked(values.data(), &gid, 1, INSERT_VALUES);
    }
    out.compress();
    return out;
  }
}

template <std::size_t NFields, typename PhysicsType>
inline void exportVelocityField(
    const shallow_water_example::MeshType& mesh,
    shallow_water_example::DGAssembly<NFields>& dg_assembly,
    const PhysicsType& physics,
    const std::string& mesh_kind,
    std::size_t mesh_index,
    const std::string& experiment_name) {
  static_assert(
      PhysicsAssemblyModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsAssemblyModel interface");

  namespace postproc = vulpes::postprocessing;

  const std::filesystem::path output_dir =
      std::filesystem::path("output_vtk") / experiment_name;
  std::filesystem::create_directories(output_dir);

  const auto cx_velocity_expr = vulpes::fe::FeExpressionFunctionWrapper<dim>(
      [&physics](const auto& pt) { return physics.velocityAtPoint(pt)[0]; }, 0);
  const auto cy_velocity_expr = vulpes::fe::FeExpressionFunctionWrapper<dim>(
      [&physics](const auto& pt) { return physics.velocityAtPoint(pt)[1]; }, 0);

  const auto cx_velocity = dg_assembly.projectExpression(cx_velocity_expr);
  const auto cy_velocity = dg_assembly.projectExpression(cy_velocity_expr);

  const auto& dof_handler = dg_assembly.getContext().dof_handler;
  const auto& cell_manager = dg_assembly.getContext().cell_manager;

  vulpes::geometry::MeshExporterSubmesh exporter(mesh, 10);
  exporter.attachVertexData(
      "cx", postproc::projectSolutionSubmesh(
                exporter, dof_handler, cell_manager, cx_velocity));
  exporter.attachVertexData(
      "cy", postproc::projectSolutionSubmesh(
                exporter, dof_handler, cell_manager, cy_velocity));

  const std::string mesh_label =
      buildOutputMeshLabel(mesh, mesh_kind, mesh_index);
  exporter.save((output_dir / ("velocity_" + mesh_label + ".vtu")).string());
}

}  // namespace utilities

#endif  // VULPES_EXAMPLES_ASSEMBLY_SHALLOW_WATER_PHYSICS_UTILITIES_HPP_
