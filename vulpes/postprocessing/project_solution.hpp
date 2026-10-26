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

// Author: Francesco Rosnati <francesco.rosnati@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

// TODO
/*
  1) In the projectSolutionSubmesh() we have to add a check: the current
  implementation only works if the DoFs are reoredered with:
  dof_handler.renumberMpiSubdomainWise();
  In parallel version that function should always be called.
  2) Even better would be to call dof_handler.renumberMpiSubdomainWise()
  automatically hen mesh is parallel.
*/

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
 * @brief Evaluate a solution vector on the vertices of a mesh.
 *
 * The solution is a la::Vector containing the coefficients of the finite
 * element basis. The basis can be nodal or modal.
 *
 * @tparam MeshType Mesh type.
 * @tparam FeSpaceType Finite element space type.
 *
 * @param dof_handler Cell-to-dof connectivity.
 * @param cell_manager Mesh and finite element cell data.
 * @param solution Coefficients of the finite element basis.
 *
 * @return Matrix of size block_size x number_of_vertices.
 *
 * @warning Full-mesh projection is not supported for parallel meshes.
 */
template <typename MeshType, typename FeSpaceType>
Eigen::MatrixXd projectSolution(
    const dofs::DofHandler<MeshType>& dof_handler,
    const assemble::CellManager<MeshType, FeSpaceType>& cell_manager,
    const la::Vector& solution) {
  static_assert(
      !MeshType::parallel(),
      "projectSolution() on full mesh is not supported for parallel meshes. "
      "Use projectSolutionSubmesh() instead.");

  using index_t = MeshType::index_t;
  using Point = MeshType::SelfPoint;

  const auto& mesh = cell_manager.getMesh();
  const auto n_cells = mesh.numCells();
  const auto& vtxs = mesh.getVertexes();
  const auto& fe_space = cell_manager.getFeSpace();
  const auto& basis = fe_space.getBasisFast();

  constexpr bool need_scaling = FeSpaceType::needBasisScaling();

  // TODO: manage MPI --> (Francesco) I'd avoid to parallelize
  // this function cause final step (averaging) is non independent
  // (on shared vertices)
  const auto bs = solution.getBlockSize();
  const auto sol_data = solution.toEigenMap();

  Eigen::MatrixXd solution_on_vtxs = Eigen::MatrixXd::Zero(bs, vtxs.size());
  for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    const auto& cell = cell_manager.getCells()[cell_id];
    const auto scaling =
        std::sqrt(cell_manager.getMapping(cell_id)->jacobianDet({}));
    const auto dof_ids = dof_handler.getCellToDof()[cell_id];
    const auto cell_vtxs = mesh.getCellToVtxMap()[cell_id];
    for (index_t loc_vtx_id = 0; loc_vtx_id < cell_vtxs.size(); ++loc_vtx_id) {
      const Point ref_pt = cell->vtxs().col(loc_vtx_id);
      for (std::size_t fn_id = 0; fn_id < basis.size(); ++fn_id) {
        const double fn_eval = basis[fn_id].evaluate(ref_pt);
        for (PetscInt b = 0; b < bs; ++b) {
          if constexpr (need_scaling) {
            const double coef = sol_data[dof_ids[fn_id] * bs + b] / scaling;
            solution_on_vtxs(b, cell_vtxs[loc_vtx_id]) += coef * fn_eval;
          } else {
            const double coef = sol_data[dof_ids[fn_id] * bs + b];
            solution_on_vtxs(b, cell_vtxs[loc_vtx_id]) += coef * fn_eval;
          }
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
 * @brief Evaluate a finite element solution on the vertices of the mesh
 * sub-triangulation used for visualization.
 *
 * The solution is a la::Vector containing the coefficients of the finite
 * element basis. The basis can be nodal or modal. For each original mesh cell,
 * the solution is evaluated at the vertices of the corresponding VTK subgrid.
 *
 * @tparam MeshType Mesh type.
 * @tparam FeSpaceType Finite element space type.
 *
 * @param mesh_exporter Submesh exporter containing the generated VTK subgrids.
 * @param dof_handler Cell-to-dof connectivity.
 * @param cell_manager Mesh, mappings, and finite element cell data.
 * @param solution Coefficients of the finite element basis.
 *
 * @return CRS map containing one row per exported cell/subgrid. Each row stores
 *         the projected values on that subgrid, flattened as
 *         vertex_id * block_size + component.
 *
 * @note In parallel, only owned cells are projected. The function assumes that
 *       the dofs of owned cells are locally owned by the rank, as expected for
 *       the DG/modal workflow.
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

  if constexpr (MeshType::parallel()) {
    PetscCheckAbort(
        dof_handler.hasRenumbering(), PETSC_COMM_WORLD,
        PETSC_ERR_ARG_WRONGSTATE,
        "projectSolutionSubmesh in parallel needs renumberMpiSubdomainWise() "
        "(dof_distrib_type 2)");
  }

  const auto& mesh = cell_manager.getMesh();
  const index_t n_cells = [&]() -> index_t {
    if constexpr (MeshType::parallel()) {
      return mesh.nOwnedCells();
    } else {
      return mesh.numCells();
    }
  }();
  const auto& fe_space = cell_manager.getFeSpace();
  const auto& basis = fe_space.getBasisFast();
  const auto& vtk_grids = mesh_exporter.getVtkGrids();
  constexpr bool need_scaling = FeSpaceType::needBasisScaling();

  const auto bs = solution.getBlockSize();
  const auto sol_data = solution.toLocalEigenMap();
  // range of global DoF IDs that the rank owns, in serial execution all DoFs
  const auto ownership_range = solution.getOwnershipRange();

  // helper to read locally-owned coefficient for global
  // DoF given by dof_id and component b
  const auto get_coef = [&](index_t dof_id, PetscInt b) -> double {
    const PetscInt global_scalar_id = static_cast<PetscInt>(dof_id) * bs + b;
    assert(global_scalar_id >= ownership_range[0]);
    assert(global_scalar_id < ownership_range[1]);
    const PetscInt local_scalar_id = global_scalar_id - ownership_range[0];
    assert(local_scalar_id >= 0);
    assert(local_scalar_id < sol_data.size());
    return static_cast<double>(sol_data[local_scalar_id]);
  };

  datastructure::CrsMap<double, index_t> solution_on_vtxs;
  solution_on_vtxs.indices().push_back(0);
  std::vector<double> cell_vtx_evals;
  assert(static_cast<index_t>(vtk_grids.size()) == n_cells);
  for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
    const auto dof_ids = dof_handler.getCellToDof()[cell_id];
    const auto scaling =
        std::sqrt(cell_manager.getMapping(cell_id)->jacobianDet({}));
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
          if constexpr (need_scaling) {
            const double coef = get_coef(dof_ids[fn_id], b) / scaling;
            cell_vtx_evals[loc_vtx_id * bs + b] += coef * fn_eval;
          } else {
            const double coef = get_coef(dof_ids[fn_id], b);
            cell_vtx_evals[loc_vtx_id * bs + b] += coef * fn_eval;
          }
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
