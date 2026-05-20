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
#include <memory>
#include <type_traits>
#include <vector>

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

template <
    std::size_t NFields,
    std::size_t VecSize,
    typename PhysicsType>
inline vulpes::fe::FeExpressionFunctionWrapper<dim, VecSize>
makeComponentBlockExpression(
    const PhysicsType& physics,
    real_t time,
    bool initial,
    std::size_t component_offset) {
  static_assert(
      PhysicsTimeModel<PhysicsType>,
      "PhysicsType must satisfy PhysicsTimeModel interface");

  using FuncT =
      typename vulpes::fe::FeExpressionFunctionWrapper<dim, VecSize>::FuncT;
  FuncT wrapper = [&physics, time, initial, component_offset](
                      const Eigen::Vector<real_t, dim>& pt) {
    const auto state =
        initial ? physics.initialStateAtPoint(pt)
                : physics.exactStateAtPoint(pt, time);
    Eigen::Vector<real_t, VecSize> out;
    for (std::size_t i = 0; i < VecSize; ++i) {
      out[static_cast<Eigen::Index>(i)] =
          extractStateComponent<NFields>(state, component_offset + i);
    }
    return out;
  };
  return vulpes::fe::FeExpressionFunctionWrapper<dim, VecSize>(wrapper, 0);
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
    return dg_assembly.projectExpression(state_expr);
  }

  auto state_expr = physics.exactSolutionAtTime(time);
  return dg_assembly.projectExpression(state_expr);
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
  vulpes::la::Vector out(dof_handler, NFields);

  // Use vector test functions on a dim-sized contiguous block when the state
  // layout is either pure vector (NFields == dim) or shallow-water-like
  // (NFields == dim + 1, with first scalar followed by dim momentum fields).
  // Other layouts fall back to scalar-per-component projection.
  constexpr bool use_vector_block = (NFields == dim || NFields == dim + 1);
  constexpr std::size_t vector_block_size = dim;
  constexpr std::size_t vector_block_offset = (NFields == dim + 1) ? 1 : 0;

  std::vector<vulpes::la::Vector> scalar_comps;
  std::vector<std::size_t> scalar_ids;
  scalar_comps.reserve(NFields);
  scalar_ids.reserve(NFields);

  std::unique_ptr<vulpes::la::Vector> vec_block;
  bool has_vec_block = false;

  if constexpr (use_vector_block) {
    const auto expr_vec = makeComponentBlockExpression<
        NFields,
        vector_block_size>(physics, time, initial, vector_block_offset);
    vec_block = std::make_unique<vulpes::la::Vector>(
      dg_assembly.template projectExpressionBlockedSubset<vector_block_size>(
        expr_vec, vector_block_offset));
    has_vec_block = true;
  }

  for (std::size_t f = 0; f < NFields; ++f) {
    const bool in_vec_block =
        has_vec_block &&
        (f >= vector_block_offset) &&
        (f < vector_block_offset + vector_block_size);
    if (in_vec_block) {
      continue;
    }
    const auto expr = makeComponentExpression<NFields>(physics, time, initial, f);
    scalar_ids.push_back(f);
    scalar_comps.push_back(dg_assembly.projectExpression(expr));
  }

  const auto range = has_vec_block
      ? vec_block->getOwnershipRange()
      : scalar_comps[0].getOwnershipRange();
  const PetscInt block_begin = range[0] / static_cast<PetscInt>(NFields);
  const PetscInt block_end = range[1] / static_cast<PetscInt>(NFields);

  std::vector<PetscScalar> values(NFields, 0.0);
  for (PetscInt b = block_begin; b < block_end; ++b) {
    const PetscInt local_block = b - block_begin;
    const PetscInt local_base = local_block * static_cast<PetscInt>(NFields);

    std::fill(values.begin(), values.end(), 0.0);

    if (has_vec_block) {
      const auto vec_map = vec_block->toEigenMap();
      for (std::size_t f = vector_block_offset;
           f < vector_block_offset + vector_block_size;
           ++f) {
        values[f] = vec_map[local_base + static_cast<PetscInt>(f)];
      }
    }

    for (std::size_t k = 0; k < scalar_comps.size(); ++k) {
      const std::size_t f = scalar_ids[k];
      values[f] = scalar_comps[k].toEigenMap()[local_base];
    }

    out.insertValuesBlocked(values.data(), &b, 1, INSERT_VALUES);
  }
  out.compress();
  return out;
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
