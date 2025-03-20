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

#ifndef VULPES_ASSEMBLE_DG_UTILS_HPP_
#define VULPES_ASSEMBLE_DG_UTILS_HPP_

#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"

namespace vulpes {
namespace assemble {
namespace dg {

template <std::size_t Dim>
auto createPenaltyExpression(std::size_t order, double gamma) {
  return fe::FeExpressionCellConstantNeedNeigh<Dim>(
      [order, gamma](
          const fe::FeValues<Dim>& fe_values,
          const fe::CellsType<Dim>& cells) {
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

}  // namespace dg
}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_DG_UTILS_HPP_
