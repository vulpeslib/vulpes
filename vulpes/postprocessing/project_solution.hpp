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

#ifndef VULPES_POSTPROCESSING_PROJECT_SOLUTION_HPP_
#define VULPES_POSTPROCESSING_PROJECT_SOLUTION_HPP_

#include <vector>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/geometry/mesh_exporter.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace postprocessing {

/**
 *  @brief Evaluate solution (that is, la::Vector with coefficients of the
 * basis, can be either nodal or modal) on vtxs of a mesh.
 */
template <typename MeshType, typename FeSpaceType>
Eigen::MatrixXd projectSolution(
    const dofs::DofHandler<MeshType>& dof_handler,
    const assemble::CellManager<MeshType, FeSpaceType>& cell_manager,
    const la::Vector& solution) {
  using index_t = MeshType::index_t;
  using Point = MeshType::SelfPoint;

  const auto& mesh = cell_manager.getMesh();
  const auto n_cells = mesh.numCells();
  const auto& vtxs = mesh.getVertexes();
  const auto& fe_space = cell_manager.getFeSpace();
  const auto& basis = fe_space.getBasisFast();

  // TODO: manage MPI
  const auto bs = solution.getBlockSize();
  const auto sol_data = solution.toEigenMap();

  Eigen::MatrixXd solution_on_vtxs = Eigen::MatrixXd::Zero(bs, vtxs.size());
  for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    const auto& cell = cell_manager.getCells()[cell_id];
    const auto dof_ids = dof_handler.getCellToDof()[cell_id];
    const auto cell_vtxs = mesh.getCellToVtxMap()[cell_id];
    for (index_t loc_vtx_id = 0; loc_vtx_id < cell_vtxs.size(); ++loc_vtx_id) {
      const Point ref_pt = cell->vtxs().col(loc_vtx_id);
      for (std::size_t fn_id = 0; fn_id < basis.size(); ++fn_id) {
        const double fn_eval = basis[fn_id].evaluate(ref_pt);
        for (PetscInt b = 0; b < bs; ++b) {
          const double coef = sol_data[dof_ids[fn_id] * bs + b];
          solution_on_vtxs(b, cell_vtxs[loc_vtx_id]) += coef * fn_eval;
        }
      }
    }
  }
  // if the space is discontinuous we average on the vertices
  if (fe_space.getNumDofsForSubdimEntity(0) == 0) {
    for (std::size_t vtx_id = 0; vtx_id < vtxs.size(); ++vtx_id) {
      for (PetscInt b = 0; b < bs; ++b) {
        solution_on_vtxs(b, vtx_id) /= mesh.getVtxToCellMap()[vtx_id].size();
      }
    }
  }
  return solution_on_vtxs;
}

/**
 *  @brief Evaluate solution (that is, la::Vector with coefficients of the
 * basis, can be either nodal or modal) on vtxs of sub-triangulation of a mesh
 * (for visualization purposes only).
 */
template <typename MeshType, typename FeSpaceType>
datastructure::CrsMap<double, typename MeshType::index_t>
projectSolutionSubmesh(
    const geometry::MeshExporterSubmesh<MeshType>& mesh_exporter,
    const dofs::DofHandler<MeshType>& dof_handler,
    const assemble::CellManager<MeshType, FeSpaceType>& cell_manager,
    const la::Vector& solution) {
  using index_t = MeshType::index_t;
  using Point = MeshType::SelfPoint;

  const auto& mesh = cell_manager.getMesh();
  const auto n_cells = mesh.numCells();
  const auto& fe_space = cell_manager.getFeSpace();
  const auto& basis = fe_space.getBasisFast();
  const auto& vtk_grids = mesh_exporter.getVtkGrids();

  // TODO: manage MPI
  const auto bs = solution.getBlockSize();
  const auto sol_data = solution.toEigenMap();

  datastructure::CrsMap<double, index_t> solution_on_vtxs;
  solution_on_vtxs.indices().push_back(0);
  std::vector<double> cell_vtx_evals;
  assert(static_cast<index_t>(vtk_grids.size()) == n_cells);
  for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    const auto dof_ids = dof_handler.getCellToDof()[cell_id];
    auto vtk_grid = vtk_grids[cell_id];
    vtkPoints* points = vtk_grid->GetPoints();
    const auto n_loc_vtxs = points->GetNumberOfPoints();
    cell_vtx_evals.resize(n_loc_vtxs * bs);
    std::fill(cell_vtx_evals.begin(), cell_vtx_evals.end(), 0.0);
    for (index_t loc_vtx_id = 0; loc_vtx_id < n_loc_vtxs; ++loc_vtx_id) {
      static_assert(
          Point::RowsAtCompileTime > 0 && Point::RowsAtCompileTime <= 3);
      double point_buffer[3];
      points->GetPoint(loc_vtx_id, point_buffer);
      Eigen::Map<Point> ref_pt(point_buffer);
      cell_manager.getMapping(cell_id)->transformInv_(ref_pt);
      for (std::size_t fn_id = 0; fn_id < basis.size(); ++fn_id) {
        const double fn_eval = basis[fn_id].evaluate(ref_pt);
        for (PetscInt b = 0; b < bs; ++b) {
          const double coef = sol_data[dof_ids[fn_id] * bs + b];
          cell_vtx_evals[loc_vtx_id * bs + b] += coef * fn_eval;
        }
      }
    }
    solution_on_vtxs.pushBack(cell_vtx_evals);
  }
  return solution_on_vtxs;
}

}  // namespace postprocessing
}  // namespace vulpes

#endif  // VULPES_POSTPROCESSING_PROJECT_SOLUTION_HPP_
