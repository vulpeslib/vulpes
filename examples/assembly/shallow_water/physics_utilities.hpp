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
#include <type_traits>
#include <vector>

#include <Eigen/Core>

#include "examples/assembly/shallow_water/runtime_utilities.hpp"
#include "vulpes/la/vector_block_utils.hpp"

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
    const StateType& state, std::size_t component) {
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
  FuncT wrapper = [&physics, time, initial,
                   component](const Eigen::Vector<real_t, dim>& pt) {
    const auto state = initial ? physics.initialStateAtPoint(pt)
                               : physics.exactStateAtPoint(pt, time);
    return extractStateComponent<NFields>(state, component);
  };
  return vulpes::fe::FeExpressionFunctionWrapper<dim>(wrapper, 0);
}

template <
    std::size_t NFields,
    typename PhysicsType,
    typename DGAssemblyType,
    std::enable_if_t<NFields == 1, int> = 0>
inline vulpes::la::Vector projectStateFromPhysics(
    DGAssemblyType& dg_assembly,
    const PhysicsType& physics,
    real_t time,
    bool initial) {
  static_assert(
      PhysicsTimeModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsTimeModel interface");

  if (initial) {
    const auto& state_expr = physics.initialCondition();
    auto& context = dg_assembly.getContext();
    return vulpes::assemble::dg::l2ProjectExpressionScalar(
        dg_assembly.getMesh(),
        context.cell_manager,
        context.dof_handler,
        context.fe_space,
        state_expr,
        dg_assembly.massMatrix(),
        0);
  }

  auto state_expr = physics.exactSolutionAtTime(time);
  auto& context = dg_assembly.getContext();
  return vulpes::assemble::dg::l2ProjectExpressionScalar(
      dg_assembly.getMesh(),
      context.cell_manager,
      context.dof_handler,
      context.fe_space,
      state_expr,
      dg_assembly.massMatrix(),
      0);
}

template <
    std::size_t NFields,
    typename PhysicsType,
    typename DGAssemblyType,
    std::enable_if_t<(NFields > 1), int> = 0>
inline vulpes::la::Vector projectStateFromPhysics(
    DGAssemblyType& dg_assembly,
    const PhysicsType& physics,
    real_t time,
    bool initial) {
  static_assert(
      PhysicsTimeModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsTimeModel interface");

  auto& dof_handler = dg_assembly.getContext().dof_handler;

  // Project each scalar component independently and then merge into a blocked
  // vector.
  std::vector<vulpes::la::Vector> scalar_comps;
  scalar_comps.reserve(NFields);
  auto& context = dg_assembly.getContext();
  for (std::size_t f = 0; f < NFields; ++f) {
    const auto expr =
        makeComponentExpression<NFields>(physics, time, initial, f);
    scalar_comps.push_back(vulpes::assemble::dg::l2ProjectExpressionScalar(
        dg_assembly.getMesh(),
        context.cell_manager,
        context.dof_handler,
        context.fe_space,
        expr,
        dg_assembly.massMatrix(),
        f));
  }

  return vulpes::la::mergeBlockedVector<NFields>(scalar_comps, dof_handler);
}

template <typename MeshType, typename DGAssemblyType, typename PhysicsType>
inline void exportVelocityField(
    const MeshType& mesh,
    DGAssemblyType& dg_assembly,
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

    auto& context = dg_assembly.getContext();
    const auto cx_velocity = vulpes::assemble::dg::l2ProjectExpressionScalar(
      dg_assembly.getMesh(),
      context.cell_manager,
      context.dof_handler,
      context.fe_space,
      cx_velocity_expr,
      dg_assembly.massMatrix(),
      0);
    const auto cy_velocity = vulpes::assemble::dg::l2ProjectExpressionScalar(
      dg_assembly.getMesh(),
      context.cell_manager,
      context.dof_handler,
      context.fe_space,
      cy_velocity_expr,
      dg_assembly.massMatrix(),
      0);

    const auto& dof_handler = context.dof_handler;
    const auto& cell_manager = context.cell_manager;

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
