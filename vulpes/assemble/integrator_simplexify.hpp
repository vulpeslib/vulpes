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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_

#include <algorithm>
#include <iostream>
#include <memory>
#include <tuple>

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/fe/fe_spaces/fe_scaled_monomials.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace assemble {

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorSimplexify : public WeakFormIntegratorBase<
                                         MeshType,
                                         FeExpressionTuple,
                                         FeExpressionFaceTuple> {
 public:
  using index_t = typename MeshType::index_t;
  using WeakFormIntegratorBaseType = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTuple,
      FeExpressionFaceTuple>;
  static inline constexpr std::size_t dim = MeshType::self_dim;
  static inline constexpr uint32_t s_n_expr =
      WeakFormIntegratorBaseType::s_n_expr;
  static inline constexpr uint32_t s_n_face_expr =
      WeakFormIntegratorBaseType::s_n_face_expr;
  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;

  WeakFormIntegratorSimplexify(
      const MeshType& mesh,
      const dofs::DofHandler<MeshType>& dof_handler,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(
            mesh, dof_handler, fe_expression, fe_expression_face) {
    // cache quadrature rule
    m_qrule_d_ref = qrule::QuadratureLibrary<dim, double>::getRule(
        qrule::QuadratureElemType::Simplex, this->m_order);
    m_qrule_d = *m_qrule_d_ref;
    //
    m_qrule_bndry_d_ref = qrule::QuadratureLibrary<dim - 1, double>::getRule(
        qrule::QuadratureElemType::Simplex, this->m_order_face);
    m_qrule_bndry_d.nodes.resize(m_qrule_bndry_d_ref->nodes.size());
  }

  void integrate(index_t cell_id) override {
    this->m_integrals.setZero();
    const std::size_t n_q_nodes_simplex = m_qrule_d.nodes.size();
    // WARNING: we assume all the expression we integrate have the same FeSpace
    const auto& fe_space = std::get<0>(this->m_fe_expression)->feSpace();
    const uint32_t n_dof_loc = fe_space.getBasis().size();

    const bool need_neigh =
        this->m_update_flags_face & fe::UpdateNeighborValues;
    if (need_neigh) {
      m_fe_values.createNeighValues();
    }
    m_fe_values.setCellId(cell_id);

    // TODO: cache cell
    constexpr auto cell_options = FeType::cellInitOptions();
    if (!this->m_cells[cell_id]) {
      this->m_cells[cell_id] =
          std::make_unique<geometry::Cell<dim, double, index_t>>(
              this->m_mesh, cell_id, cell_options);
    }
    auto& cell = *this->m_cells[cell_id];
    const auto mapping = fe_space.getMapping(cell);
    // map cell to reference frame
    for (int64_t i = 0; i < cell.vtxs().cols(); ++i) {
      mapping.transformInv_({&cell.vtxs()(0, i), dim});
    }
    geometry::Simplexify<dim> simplexification(cell, need_neigh);
    const auto& simplex = simplexification.getSimplexesList();
    const auto& vertexes = simplexification.getPointList();
    // for each simplex
    for (int32_t k = 0; k < simplexification.getNumSimplexes(); ++k) {
      // build the transformation from the reference simplex
      const Eigen::Vector<double, dim> traslation =
          vertexes.col(simplex.coeff(0, k));
      Eigen::Matrix<double, dim, dim> jacobian;
      for (std::size_t d = 0; d < dim; ++d) {
        jacobian.col(d) = vertexes.col(simplex.coeff(d + 1, k)) - traslation;
      }
      const double jacDet = std::abs(vmath::determinant(jacobian));
      // map the q nodes to the simplex
      for (std::size_t q = 0; q < n_q_nodes_simplex; ++q) {
        m_qrule_d.nodes[q].weight = m_qrule_d_ref->nodes[q].weight * jacDet;
        const Eigen::Map<const Eigen::Vector<double, dim>> pt_map_src(
            m_qrule_d_ref->nodes[q].point.data());
        Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
            m_qrule_d.nodes[q].point.data());
        pt_map_dst = jacobian * pt_map_src + traslation;
      }
      // update evaluations and mappings
      m_fe_values.evalOnReferenceFrame(fe_space.getBasisFast(), m_qrule_d);
      m_fe_values.evalAndApplyMapping(
          mapping, this->m_update_flags | fe::UpdateWeights);
      // apply quadrature rule for each pair basis function (i, j)
      for (uint32_t q = 0; q < n_q_nodes_simplex; ++q) {
        for (uint32_t i = 0; i < n_dof_loc; ++i) {
          // TODO: it is worth it to make further local copies
          // of data used in the expression to increase cache locality
          // this should have ~10% speed-up
          for (uint32_t j = 0; j < n_dof_loc; ++j) {
            uint32_t expr_id = 0;
            // TODO: evaluate if the std::apply is better as the most inner
            // loop (like now) or in the most outer loop
            std::apply(
                [this, &expr_id, i, j, q](auto&&... exprs) {
                  ((this->m_integrals(i, j, expr_id++) +=
                    exprs->evaluate(m_fe_values, i, j, q) *
                    m_fe_values.weights()[q]),
                   ...);
                },
                this->m_fe_expression);
          }
        }
      }
    }

    if constexpr (s_n_face_expr) {
      // loop on faces
      this->m_face_integrals.setZero();
      const auto nfaces = cell.nfaces();
      const auto n_neigh = this->m_mesh.getDualMap()[cell_id].size();
      if (this->m_face_integrals_neigh.dimension(3) < n_neigh) {
        this->m_face_integrals_neigh.resize(
            n_dof_loc, n_dof_loc, s_n_face_expr, n_neigh);
      }
      this->m_face_integrals_neigh.setZero();
      const std::size_t n_q_nodes_subsimplex = m_qrule_bndry_d.nodes.size();

      for (int32_t face_id = 0; face_id < nfaces; ++face_id) {
        m_fe_values.setFaceId(face_id);
        index_t neigh_cell_id = -1;
        index_t loc_neigh_cell_id = -1;
        bool have_neigh = true;
        // find to which neighbor cell this face belongs to
        if (need_neigh) {
          // find global face id
          const auto glob_face_id =
              this->m_mesh.getCellToFacetMap()[cell_id][face_id];
          // find the two cells to which this face belongs to
          const auto cell_ids = this->m_mesh.getFacetToCellMap()[glob_face_id];
          // find the cell that is not cell_id
          neigh_cell_id = cell_ids[(cell_ids[0] == cell_id)];
          have_neigh =
              (neigh_cell_id != static_cast<decltype(neigh_cell_id)>(-1));
          if (have_neigh) {
            // find the local_cell_id in dual map from global id
            const auto& dual_map = this->m_mesh.getDualMap();
            const auto neighs_begin = dual_map[cell_id].begin();
            const auto neighs_end = dual_map[cell_id].end();
            loc_neigh_cell_id = std::distance(
                neighs_begin,
                std::find(neighs_begin, neighs_end, neigh_cell_id));
            assert(loc_neigh_cell_id < dual_map[cell_id].size());
            this->m_fe_values.neighValues().setCellId(neigh_cell_id);

            const auto neigh_cell_to_facet =
                this->m_mesh.getCellToFacetMap()[neigh_cell_id];
            const auto loc_neigh_face_id = std::distance(
                neigh_cell_to_facet.begin(),
                std::find(
                    neigh_cell_to_facet.begin(), neigh_cell_to_facet.end(),
                    glob_face_id));
            assert(loc_neigh_face_id < neigh_cell_to_facet.size());
            this->m_fe_values.neighValues().setFaceId(loc_neigh_face_id);
            if (!this->m_cells[neigh_cell_id]) {
              this->m_cells[neigh_cell_id] =
                  std::make_unique<geometry::Cell<dim, double, index_t>>(
                      this->m_mesh, neigh_cell_id, cell_options);
            }
          }
        }
        // iterate face sub-simplifixation
        const auto face_subsimplexes =
            simplexification.getSubsimplexesListFacet(face_id);
        const auto nsubsimplexes = face_subsimplexes.cols();
        const auto simplexification_pts = simplexification.getPointList();
        for (int64_t k = 0; k < nsubsimplexes; ++k) {
          // build the transformation from the reference simplex
          const Eigen::Vector<int32_t, dim> subsimplex =
              face_subsimplexes.col(k);
          Eigen::Vector<double, dim> traslation =
              simplexification_pts.col(subsimplex[0]);
          Eigen::Matrix<double, dim, dim - 1> jacobian;
          for (std::size_t d = 0; d < dim - 1; ++d) {
            jacobian.col(d) =
                simplexification_pts.col(subsimplex[d + 1]) - traslation;
          }
          // map the q nodes to the simplex
          for (std::size_t q = 0; q < n_q_nodes_subsimplex; ++q) {
            m_qrule_bndry_d.nodes[q].weight =
                m_qrule_bndry_d_ref->nodes[q].weight;
            const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
                m_qrule_bndry_d_ref->nodes[q].point.data());
            Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
                m_qrule_bndry_d.nodes[q].point.data());
            pt_map_dst = jacobian * pt_map_src + traslation;
          }

          // update evaluations and mappings
          m_fe_values.evalOnReferenceFrame(
              fe_space.getBasisFast(), m_qrule_bndry_d);
          const auto normal = cell.normals().col(face_id);
          m_fe_values.setFaceNormal(normal.normalized());
          auto bnd_mapping = mapping;
          bnd_mapping.setJacobianDet(normal.norm());
          m_fe_values.evalAndApplyMapping(
              bnd_mapping, this->m_update_flags_face | fe::UpdateWeights);
          if (need_neigh && have_neigh) {
            // map reference quadrature nodes to the one in the bounding
            // box inverse bbox -> neigh bbox
            const auto neigh_mapping =
                fe_space.getMapping(*this->m_cells[neigh_cell_id]);
            const Eigen::Array<double, dim, 1> compose_jacobian_bbox =
                neigh_mapping.getJacobianInv().array() *
                mapping.getJacobian().array();
            const Eigen::Array<double, dim, 1> compose_translation_bbox =
                neigh_mapping.getJacobianInv().array() *
                    mapping.getTranslation().array() +
                neigh_mapping.getTranslationInv().array();
            // map the q nodes to the simplex
            jacobian.array().colwise() *= compose_jacobian_bbox;
            traslation = compose_jacobian_bbox * traslation.array() +
                         compose_translation_bbox;
            for (std::size_t q = 0; q < n_q_nodes_subsimplex; ++q) {
              m_qrule_bndry_d.nodes[q].weight =
                  m_qrule_bndry_d_ref->nodes[q].weight;
              const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
                  m_qrule_bndry_d_ref->nodes[q].point.data());
              Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
                  m_qrule_bndry_d.nodes[q].point.data());
              pt_map_dst = jacobian * pt_map_src + traslation;
            }

            // compute updated evaluation
            m_fe_values.neighValues().evalOnReferenceFrame(
                fe_space.getBasisFast(), m_qrule_bndry_d);
            m_fe_values.neighValues().evalAndApplyMapping(
                neigh_mapping, this->m_update_flags_face);
          }
          // apply quadrature rule for each pair basis function (i, j)

          m_fe_values.setHasFaceNeigh(have_neigh);
          // TODO: evaluate if the std::apply is better as the most
          // inner loop or in the most outer loop
          vutils::for_each_idxed(
              this->m_fe_expression_face,
              [this, have_neigh, n_q_nodes_subsimplex, n_dof_loc,
               loc_neigh_cell_id](const auto& expr, Eigen::Index expr_id) {
                const bool expr_need_neigh =
                    expr->computeUpdateFlags() & fe::UpdateNeighborValues;
                if (expr_need_neigh && (!have_neigh)) {
                  return;
                }
                double* data_ptr = expr_need_neigh
                                       ? &this->m_face_integrals_neigh(
                                             0, 0, expr_id, loc_neigh_cell_id)
                                       : &this->m_face_integrals(0, 0, expr_id);
                Eigen::Map<Eigen::MatrixXd> curr_integral(
                    data_ptr, n_dof_loc, n_dof_loc);
                expr->precompute(m_fe_values, this->m_cells);
                for (uint32_t q = 0; q < n_q_nodes_subsimplex; ++q) {
                  for (uint32_t i = 0; i < n_dof_loc; ++i) {
                    for (uint32_t j = 0; j < n_dof_loc; ++j) {
                      curr_integral(i, j) +=
                          expr->evaluate(m_fe_values, i, j, q) *
                          m_fe_values.weights()[q];
                    }
                  }
                }
              });
        }
      }
    }
  }

 protected:
  fe::FeValues<dim> m_fe_values;
  std::shared_ptr<qrule::QuadratureRule<double, dim>> m_qrule_d_ref = nullptr;
  qrule::QuadratureRule<double, dim> m_qrule_d;
  std::shared_ptr<qrule::QuadratureRule<double, dim - 1>> m_qrule_bndry_d_ref =
      nullptr;
  qrule::QuadratureRule<double, dim> m_qrule_bndry_d;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
