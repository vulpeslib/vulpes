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
  static inline constexpr index_t s_n_expr =
      WeakFormIntegratorBaseType::s_n_expr;
  static inline constexpr index_t s_n_face_expr =
      WeakFormIntegratorBaseType::s_n_face_expr;
  static inline constexpr index_t s_n_expr_bilinear =
      WeakFormIntegratorBaseType::s_n_expr_bilinear;
  static inline constexpr index_t s_n_expr_linear =
      WeakFormIntegratorBaseType::s_n_expr_linear;
  static inline constexpr index_t s_n_face_expr_bilinear =
      WeakFormIntegratorBaseType::s_n_face_expr_bilinear;
  static inline constexpr index_t s_n_face_expr_linear =
      WeakFormIntegratorBaseType::s_n_face_expr_linear;
  using FeType = WeakFormIntegratorBaseType::FeType;
  using CellType = geometry::Cell<dim, double, index_t>;
  using MappingType = std::decay_t<decltype(FeType::getMapping(CellType{}))>;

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

  CellType& getCell(index_t cell_id, bool update_mapping = false) {
    constexpr auto cell_options = FeType::cellInitOptions();

    // create cell
    if (!this->m_cells[cell_id]) {
      this->m_cells[cell_id] =
          std::make_unique<geometry::Cell<dim, double, index_t>>(
              this->m_mesh, cell_id, cell_options);
    }

    // map cell to reference frame
    auto& cell = *this->m_cells[cell_id];
    std::unique_ptr<MappingType> mapping;
    if (!this->m_cell_is_normalized[cell_id]) {
      mapping = std::make_unique<MappingType>(
          this->m_fe_space.getMapping(*this->m_cells[cell_id]));
      mapping->transformInv_(cell.vtxs());
      this->m_cell_is_normalized[cell_id] = true;
    }
    if (update_mapping) {
      if (!mapping) {
        mapping = std::make_unique<MappingType>(
            this->m_fe_space.getMapping(*this->m_cells[cell_id]));
      }
      m_mapping = std::move(mapping);
    }
    return cell;
  }

  void integrate(index_t cell_id) override {
    preallocate(cell_id);
    auto& cell = getCell(m_cell_id, true);

    // TODO: in 2D if we integrate only on boundary we do not need
    // simplexification since the edges are already 1D simplexes
    geometry::Simplexify<dim> simplexification(cell, m_need_neigh);
    const auto& simplexes = simplexification.getSimplexesList();
    const auto& vertexes = simplexification.getPointList();
    // compute volume integrals
    if constexpr (s_n_expr) {
      // for each simplex
      for (int32_t k = 0; k < simplexification.getNumSimplexes(); ++k) {
        mapQuadraturePointsToSimplex(simplexes, vertexes, k);
        // update evaluations of basis functions and mappings
        m_fe_values.evalOnReferenceFrame(
            this->m_fe_space.getBasisFast(), m_qrule_d);
        m_fe_values.evalAndApplyMapping(
            *m_mapping, this->m_update_flags | fe::UpdateWeights);
        integrateVolumeCell();
      }
    }
    // compute boundary integrals
    if constexpr (s_n_face_expr) {
      // loop on faces
      for (m_face_id = 0; m_face_id < cell.nfaces(); ++m_face_id) {
        m_fe_values.setFaceId(m_face_id);
        findCellNeigh();
        const auto face_subsimplexes =
            simplexification.getSubsimplexesListFacet(m_face_id);
        const index_t nsubsimplexes = face_subsimplexes.cols();
        const auto simplexification_pts = simplexification.getPointList();
        // iterate face sub-simplifixation: triangles in 3D, a single line in 2D
        for (index_t k = 0; k < nsubsimplexes; ++k) {
          updateQptsAndMappingForThisAndNeigh(
              face_subsimplexes, simplexification_pts, k);
          integrateSurfaceSubcell();
        }
      }
    }
  }

 protected:
  void preallocate(index_t cell_id) {
    this->m_integrals.setZero();
    this->m_rhs.setZero();
    const uint32_t n_dof_loc = this->m_fe_space.getBasis().size();
    m_need_neigh = this->m_update_flags_face & fe::UpdateNeighborValues;
    if (m_need_neigh) {
      m_fe_values.createNeighValues();
    }
    m_cell_id = cell_id;
    m_fe_values.setCellId(m_cell_id);
    if constexpr (s_n_face_expr) {
      this->m_face_integrals.setZero();
      this->m_face_rhs.setZero();
    }
    const auto n_neigh = this->m_mesh.getDualMap()[m_cell_id].size();
    if (this->m_face_integrals_neigh.dimension(3) < n_neigh) {
      this->m_face_integrals_neigh.resize(
          n_dof_loc, n_dof_loc, s_n_face_expr, n_neigh);
    }
    this->m_face_integrals_neigh.setZero();
  }

  void mapQuadraturePointsToSimplex(
      const auto& simplexes, const auto& vertexes, int32_t k) {
    const std::size_t n_q_nodes_simplex = m_qrule_d.nodes.size();
    const Eigen::Vector<double, dim> traslation =
        vertexes.col(simplexes.coeff(0, k));
    Eigen::Matrix<double, dim, dim> jacobian;
    for (std::size_t d = 0; d < dim; ++d) {
      jacobian.col(d) = vertexes.col(simplexes.coeff(d + 1, k)) - traslation;
    }
    const double jac_det = std::abs(vmath::determinant(jacobian));
    // map the q nodes to the simplex
    for (std::size_t q = 0; q < n_q_nodes_simplex; ++q) {
      m_qrule_d.nodes[q].weight = m_qrule_d_ref->nodes[q].weight * jac_det;
      const Eigen::Map<const Eigen::Vector<double, dim>> pt_map_src(
          m_qrule_d_ref->nodes[q].point.data());
      Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
          m_qrule_d.nodes[q].point.data());
      pt_map_dst = jacobian * pt_map_src + traslation;
    }
  }

  void integrateVolumeCell() {
    auto [bilinear_fe_expression, non_bilinear_fe_expression] =
        internal::split_expression_tuple(this->m_fe_expression);
    const std::size_t n_q_nodes_simplex = m_qrule_d.nodes.size();
    const uint32_t n_dof_loc = this->m_fe_space.getBasis().size();
    std::apply(
        [this](auto&&... exprs) {
          ((exprs->precompute(this->m_fe_values, this->m_cells)), ...);
        },
        this->m_fe_expression);
    // apply quadrature rule for each pair basis function (i, j)
    for (uint32_t q = 0; q < n_q_nodes_simplex; ++q) {
      for (uint32_t i = 0; i < n_dof_loc; ++i) {
        // TODO: it is worth it to make further local copies
        // of data used in the expression to increase cache locality
        // this should have ~10% speed-up
        if constexpr (s_n_expr_bilinear) {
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
                bilinear_fe_expression);
          }
        }
        if constexpr (s_n_expr_linear) {
          uint32_t expr_id = 0;
          std::apply(
              [this, &expr_id, i, q](auto&&... exprs) {
                ((this->m_rhs(i, expr_id++) +=
                  exprs->evaluate(m_fe_values, -1, i, q) *
                  m_fe_values.weights()[q]),
                 ...);
              },
              non_bilinear_fe_expression);
        }
      }
    }
  }

  void findCellNeigh() {
    m_neigh_cell_id = -1;
    m_loc_neigh_cell_id = -1;
    m_have_neigh = false;
    // find to which neighbor cell this face belongs to
    if (m_need_neigh) {
      // find global face id
      const auto glob_face_id =
          this->m_mesh.getCellToFacetMap()[m_cell_id][m_face_id];
      // find the two cells to which this face belongs to
      const auto cell_ids = this->m_mesh.getFacetToCellMap()[glob_face_id];
      // find the cell that is not cell_id
      m_neigh_cell_id = cell_ids[(cell_ids[0] == m_cell_id)];
      m_have_neigh = (m_neigh_cell_id != static_cast<index_t>(-1));
      if (m_have_neigh) {
        // find the local_cell_id in dual map from global id
        const auto& dual_map = this->m_mesh.getDualMap();
        const auto neighs_begin = dual_map[m_cell_id].begin();
        const auto neighs_end = dual_map[m_cell_id].end();
        m_loc_neigh_cell_id = std::distance(
            neighs_begin, std::find(neighs_begin, neighs_end, m_neigh_cell_id));
        assert(m_loc_neigh_cell_id < dual_map[m_cell_id].size());
        this->m_fe_values.neighValues().setCellId(m_neigh_cell_id);

        const auto neigh_cell_to_facet =
            this->m_mesh.getCellToFacetMap()[m_neigh_cell_id];
        const auto loc_neigh_face_id = std::distance(
            neigh_cell_to_facet.begin(),
            std::find(
                neigh_cell_to_facet.begin(), neigh_cell_to_facet.end(),
                glob_face_id));
        assert(loc_neigh_face_id < neigh_cell_to_facet.size());
        this->m_fe_values.neighValues().setFaceId(loc_neigh_face_id);
        getCell(m_neigh_cell_id);
      }
    }
  }

  void updateQptsAndMappingForThisAndNeigh(
      const auto& face_subsimplexes,
      const auto& simplexification_pts,
      index_t k) {
    auto& cell = getCell(m_cell_id);
    const std::size_t n_q_nodes_subsimplex = m_qrule_bndry_d.nodes.size();
    // build the transformation from the reference (sub)simplex to subsimplex
    const Eigen::Vector<int32_t, dim> subsimplex = face_subsimplexes.col(k);
    Eigen::Vector<double, dim> traslation =
        simplexification_pts.col(subsimplex[0]);
    Eigen::Matrix<double, dim, dim - 1> jacobian;
    for (std::size_t d = 0; d < dim - 1; ++d) {
      jacobian.col(d) =
          simplexification_pts.col(subsimplex[d + 1]) - traslation;
    }
    // map the q nodes to the simplex
    for (std::size_t q = 0; q < n_q_nodes_subsimplex; ++q) {
      m_qrule_bndry_d.nodes[q].weight = m_qrule_bndry_d_ref->nodes[q].weight;
      const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
          m_qrule_bndry_d_ref->nodes[q].point.data());
      Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
          m_qrule_bndry_d.nodes[q].point.data());
      pt_map_dst = jacobian * pt_map_src + traslation;
    }

    // update evaluations and mappings
    m_fe_values.evalOnReferenceFrame(
        this->m_fe_space.getBasisFast(), m_qrule_bndry_d);
    // set the normal, needed to use the Nanson rule
    const auto normal = cell.normals().col(m_face_id);
    m_fe_values.setFaceNormal(normal.normalized());
    auto bnd_mapping = *m_mapping;
    bnd_mapping.setJacobianDet(normal.norm());
    m_fe_values.evalAndApplyMapping(
        bnd_mapping, this->m_update_flags_face | fe::UpdateWeights);
    // if we need the neigh we need the bounding box of the neigh cell
    // to compute the transformation. This is the composition of three
    // transformations since the cell is in reference configuration:
    // 1. (sub)simplex-to-reference-subsimplex
    // 2. bbox-transformation of the neigh
    // 3. inverse-bbox-tranformation of this cell
    if (m_need_neigh && m_have_neigh) {
      // map reference quadrature nodes to the one in the bounding
      // box inverse bbox -> neigh bbox
      const auto neigh_mapping =
          this->m_fe_space.getMapping(*this->m_cells[m_neigh_cell_id]);
      const Eigen::Array<double, dim, 1> compose_jacobian_bbox =
          neigh_mapping.getJacobianInv().array() *
          m_mapping->getJacobian().array();
      const Eigen::Array<double, dim, 1> compose_translation_bbox =
          neigh_mapping.getJacobianInv().array() *
              m_mapping->getTranslation().array() +
          neigh_mapping.getTranslationInv().array();
      // map the q nodes to the simplex
      jacobian.array().colwise() *= compose_jacobian_bbox;
      traslation =
          compose_jacobian_bbox * traslation.array() + compose_translation_bbox;
      for (std::size_t q = 0; q < n_q_nodes_subsimplex; ++q) {
        m_qrule_bndry_d.nodes[q].weight = m_qrule_bndry_d_ref->nodes[q].weight;
        const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
            m_qrule_bndry_d_ref->nodes[q].point.data());
        Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
            m_qrule_bndry_d.nodes[q].point.data());
        pt_map_dst = jacobian * pt_map_src + traslation;
      }
      // compute updated evaluation for the neigh
      m_fe_values.neighValues().evalOnReferenceFrame(
          this->m_fe_space.getBasisFast(), m_qrule_bndry_d);
      m_fe_values.neighValues().evalAndApplyMapping(
          neigh_mapping, this->m_update_flags_face);
    }
    m_fe_values.setHasFaceNeigh(m_have_neigh);
  }

  void integrateSurfaceSubcell() {
    const uint32_t n_dof_loc = this->m_fe_space.getBasis().size();
    const std::size_t n_q_nodes_subsimplex = m_qrule_bndry_d.nodes.size();
    // TODO: evaluate if the std::apply is better as the most
    // inner loop or in the most outer loop
    auto [bilinear_fe_expression, non_bilinear_fe_expression] =
        internal::split_expression_tuple(this->m_fe_expression_face);
    if constexpr (s_n_face_expr_bilinear) {
      vutils::for_each_idxed(
          bilinear_fe_expression, [this, n_q_nodes_subsimplex, n_dof_loc](
                                      const auto& expr, Eigen::Index expr_id) {
            const bool expr_need_neigh =
                expr->computeUpdateFlags() & fe::UpdateNeighborValues;
            if (expr_need_neigh && (!m_have_neigh)) {
              return;
            }
            double* data_ptr = expr_need_neigh
                                   ? &this->m_face_integrals_neigh(
                                         0, 0, expr_id, m_loc_neigh_cell_id)
                                   : &this->m_face_integrals(0, 0, expr_id);
            Eigen::Map<Eigen::MatrixXd> curr_integral(
                data_ptr, n_dof_loc, n_dof_loc);
            // the fe expression might want to skip a face
            // e.g. for Dirichlet boundary conditions
            if (!expr->precompute(m_fe_values, this->m_cells)) {
              return;
            }
            for (uint32_t q = 0; q < n_q_nodes_subsimplex; ++q) {
              for (uint32_t i = 0; i < n_dof_loc; ++i) {
                for (uint32_t j = 0; j < n_dof_loc; ++j) {
                  curr_integral(i, j) += expr->evaluate(m_fe_values, i, j, q) *
                                         m_fe_values.weights()[q];
                }
              }
            }
          });
    }
    if constexpr (s_n_face_expr_linear) {
      vutils::for_each_idxed(
          non_bilinear_fe_expression,
          [this, n_q_nodes_subsimplex, n_dof_loc](
              const auto& expr, Eigen::Index expr_id) {
            // the fe expression might want to skip a face
            // e.g. for Dirichlet boundary conditions
            if (!expr->precompute(m_fe_values, this->m_cells)) {
              return;
            }
            for (uint32_t q = 0; q < n_q_nodes_subsimplex; ++q) {
              for (uint32_t j = 0; j < n_dof_loc; ++j) {
                this->m_face_rhs(j, expr_id) +=
                    expr->evaluate(m_fe_values, -1, j, q) *
                    m_fe_values.weights()[q];
              }
            }
          });
    }
  }

  fe::FeValues<dim> m_fe_values;
  std::shared_ptr<qrule::QuadratureRule<double, dim>> m_qrule_d_ref = nullptr;
  qrule::QuadratureRule<double, dim> m_qrule_d;
  std::shared_ptr<qrule::QuadratureRule<double, dim - 1>> m_qrule_bndry_d_ref =
      nullptr;
  qrule::QuadratureRule<double, dim> m_qrule_bndry_d;

  bool m_need_neigh;
  bool m_have_neigh;
  index_t m_cell_id;
  index_t m_face_id;
  index_t m_neigh_cell_id;
  index_t m_loc_neigh_cell_id;
  std::unique_ptr<MappingType> m_mapping;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
