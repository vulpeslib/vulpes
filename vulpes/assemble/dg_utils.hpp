// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2025 by the Vulpes authors.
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
// Author: Yeshua Giacalone <yeshua.giacalone@mail.polimi.it>

#ifndef VULPES_ASSEMBLE_DG_UTILS_HPP_
#define VULPES_ASSEMBLE_DG_UTILS_HPP_

#include <algorithm>
#include <cmath>
#include <iostream>

#include "vulpes/dofs/dof_handler.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/la/sparse_matrix.hpp"
#include "vulpes/la/vector.hpp"

namespace vulpes {
namespace assemble {
namespace dg {

/**
 * @brief Create a penalty expression for DG methods
 * @tparam Dim Dimension of the problem
 * @param order Order of the polynomial basis
 * @param gamma Penalty parameter
 * @return Finite element expression containing the penalty value
 * @note The penalty is computed as gamma * order^2 / h, where h is the cell
 * diameter
 */
template <std::size_t Dim>
auto createPenaltyExpression(std::size_t order, double gamma) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [order, gamma](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const double penalty = gamma * order * order;
        const double p_this = penalty / cell.diameter();
        if (fe_values.hasFaceNeigh()) {
          assert(&fe_values.neighValues());
          const auto neigh_cell_id = fe_values.neighValues().getCellId();
          const auto& neigh_cell = *cells[neigh_cell_id];
          const double p_neigh = penalty / neigh_cell.diameter();
          return std::max(p_this, p_neigh);
        } else {
          return p_this;
        }
      });
}

/**
 * @brief Create a penalty expression for DG methods using the face's Kb
 * @tparam Dim Dimension of the problem
 * @param order Order of the polynomial basis
 * @param gamma Penalty parameter
 * @return Finite element expression containing the penalty value
 * @note The penalty is computed as gamma * order^2 * Cinv * (h_f / |K|),
 * where Cinv = |K| / Kb, h_f is the face diameter, |K| is the cell measure and
 * Kb is the K flat introduced in Cangiani, Dong, H. Georgoulis, Houston (2017).
 */
template <std::size_t Dim>
auto createPenaltyExpressionKb(std::size_t order, double gamma) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [order, gamma](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const auto face_id = fe_values.getFaceId();
        const double penalty = gamma * order * order;
        const double Cinv = cell.measure() / cell.faceKb()[face_id];
        const double facet_diam = cell.faceDiam()[face_id];
        const double p_this = penalty * Cinv * (facet_diam / cell.measure());
        if (fe_values.hasFaceNeigh()) {
          assert(&fe_values.neighValues());
          const auto neigh_cell_id = fe_values.neighValues().getCellId();
          const auto& neigh_cell = *cells[neigh_cell_id];
          const auto neigh_face_id = fe_values.neighValues().getFaceId();
          const double Cinv_neigh =
              neigh_cell.measure() / neigh_cell.faceKb()[neigh_face_id];
          const double p_neigh =
              penalty * Cinv_neigh * (facet_diam / neigh_cell.measure());
          return std::max(p_this, p_neigh);
        } else {
          return p_this;
        }
      });
}

/**
 * @brief Create a penalty expression for DG methods using the harmonic mean
 * between the two cells
 * @tparam Dim Dimension of the problem
 * @param order Order of the polynomial basis
 * @param gamma Penalty parameter
 * @return Finite element expression containing the penalty value
 * @note The penalty is computed as gamma * order^2 * Cinv * (h_f / |K|),
 * where Cinv = |K| / Kb, h_f is the face diameter, |K| is the cell measure and
 * Kb is the K flat introduced in Cangiani, Dong, H. Georgoulis, Houston (2017).
 * The final penalty is the harmonic mean between the two cells sharing the
 * face.
 */
template <std::size_t Dim>
auto createPenaltyExpressionHarmonic(std::size_t order, double gamma) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [order, gamma](
          const fe::FeValues<Dim>& fe_values, const fe::CellsType<Dim>& cells) {
        const auto& cell = *cells[fe_values.getCellId()];
        const auto face_id = fe_values.getFaceId();
        const double facet_diam = cell.faceDiam()(face_id);
        const double penalty = gamma * order * order;
        const double Cinv = cell.measure() / cell.faceKb()[face_id];
        const double p_this = penalty * Cinv * (facet_diam / cell.measure());

        if (fe_values.hasFaceNeigh()) {
          const auto neigh_cell_id = fe_values.neighValues().getCellId();
          const auto& neigh_cell = *cells[neigh_cell_id];
          const auto neigh_face_id = fe_values.neighValues().getFaceId();
          const double Cinv_neigh =
              neigh_cell.measure() / neigh_cell.faceKb()[neigh_face_id];
          const double p_neigh =
              penalty * Cinv_neigh * (facet_diam / neigh_cell.measure());
          // Media armonica tra p_this e p_neigh
          return 2.0 * p_this * p_neigh / (p_this + p_neigh);
        } else {
          return p_this;
        }
      });
}

/**
 * @brief Compute the error between a discrete solution and an exact one
 * @tparam MeshType Type of the mesh
 * @param dof_handler The dof handler associated to the discrete solution
 * @param u_h The discrete solution vector
 * @param u_exact The exact solution vector
 * @param matrix The matrix used to compute the error norm, if the provided
 * matrix is the mass matrix the computed error is the L2 error, if it is the
 * stiffness matrix the computed error is the H1 error
 * @return The error norm
 */
template <typename MeshType>
double computeError(
    const dofs::DofHandler<MeshType>& dof_handler,
    const la::Vector& u_h,
    const la::Vector& u_exact,
    const la::SparseMatrix& matrix) {
  // Compute the residual: error_u = u_exact - u_h
  la::Vector error_u(dof_handler, u_h.getBlockSize());
  error_u.add(-1.0, u_h);
  error_u.add(1.0, u_exact);
  error_u.compress();

  // Compute the error norm using the provided matrix
  la::Vector temp(dof_handler, u_h.getBlockSize());
  matrix.vmult(error_u, temp);  // temp = matrix * error_u
  return std::sqrt(la::dot(error_u, temp));
}

}  // namespace dg
}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_DG_UTILS_HPP_
