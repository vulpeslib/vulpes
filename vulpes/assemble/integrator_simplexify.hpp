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
  static inline constexpr index_t s_n_blocks =
      WeakFormIntegratorBaseType::nblocks;
  using FeType = WeakFormIntegratorBaseType::FeType;
  using CellType = geometry::Cell<dim, double, index_t>;
  using MappingType = std::decay_t<decltype(FeType::getMapping(CellType{}))>;

  WeakFormIntegratorSimplexify(
      const MeshType& mesh,
      CellManager<MeshType, FeType>& cell_manager,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{})
      : WeakFormIntegratorBaseType(
            mesh, cell_manager, fe_expression, fe_expression_face) {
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
    this->preallocate(cell_id);
    auto& cell = this->getCell(this->m_cell_id, true);

    // TODO: in 2D if we integrate only on boundary we do not need
    // simplexification since the edges are already 1D simplexes
    const bool need_bnd = s_n_face_expr || this->m_need_neigh_values;
    Profiler::start("simplexification");
    geometry::Simplexify<dim> simplexification(cell, need_bnd);
    Profiler::stop("simplexification");
    const auto& simplexes = simplexification.getSimplexesList();
    const auto& vertexes = simplexification.getPointList();
    // compute volume integrals
    if constexpr (s_n_expr) {
      // for each simplex
      for (int32_t k = 0; k < simplexification.getNumSimplexes(); ++k) {
        PROFILE(mapQuadraturePointsToSimplex(simplexes, vertexes, k));
        // update evaluations of basis functions and mappings
        this->m_fe_values.evalOnReferenceFrame(
            this->m_fe_space.getBasisFast(), m_qrule_d);
        this->m_fe_values.evalAndApplyMapping(
            *(this->m_mapping), this->m_update_flags | fe::UpdateWeights);
        PROFILE(integrateVolumeCell());
      }
    }
    // compute boundary integrals
    if constexpr (s_n_face_expr) {
      // loop on faces
      for (this->m_face_id = 0; this->m_face_id < cell.nfaces();
           ++this->m_face_id) {
        PROFILE(this->findCellNeigh());
        const auto face_subsimplexes =
            simplexification.getSubsimplexesListFacet(this->m_face_id);
        const index_t nsubsimplexes = face_subsimplexes.cols();
        const auto simplexification_pts = simplexification.getPointList();
        // iterate face sub-simplifixation: triangles in 3D, a single line in 2D
        for (index_t k = 0; k < nsubsimplexes; ++k) {
          PROFILE(updateQptsAndMappingForThisAndNeigh(
              face_subsimplexes, simplexification_pts, k));
          PROFILE(integrateSurfaceSubcell());
        }
      }

      if constexpr (FeType::needBasisScaling()) {
        const auto& mapping = this->m_cell_manager.getMapping(this->m_cell_id);
        const double scaling = std::sqrt(mapping->jacobianDet({}));
        this->m_face_rhs *= scaling;
      }
    }
  }

 protected:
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
          ((exprs->precompute(
               this->m_fe_values, this->m_cell_manager.getCells())),
           ...);
        },
        this->m_fe_expression);
    // apply quadrature rule for each pair basis function (i, j)
    for (uint32_t q = 0; q < n_q_nodes_simplex; ++q) {
      const double Jdx = this->m_fe_values.weights()[q];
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
                [this, &expr_id, i, j, q, Jdx, n_dof_loc](auto&&... exprs) {
                  (([this, &expr_id, i, j, q, Jdx, n_dof_loc](auto&& expr) {
                     [this, expr_id, i, j, q, Jdx, expr,
                      n_dof_loc]<std::size_t... d>(std::index_sequence<d...>) {
                       ((this->m_integrals(
                             i * s_n_blocks + d % s_n_blocks,
                             j * s_n_blocks + d / s_n_blocks, expr_id) +=
                         expr->template evaluate<
                             d % s_n_blocks, d / s_n_blocks>(
                             this->m_fe_values, i, j, q) *
                         Jdx),
                        ...);
                     }(std::make_index_sequence<s_n_blocks * s_n_blocks>{});
                     expr_id++;
                   }(exprs)),
                   ...);
                },
                bilinear_fe_expression);
          }
        }
        if constexpr (s_n_expr_linear) {
          constexpr auto UNDEF = static_cast<std::size_t>(-1);
          uint32_t expr_id = 0;
          std::apply(
              [this, &expr_id, i, q, n_dof_loc](auto&&... exprs) {
                (([this, &expr_id, i, q, n_dof_loc](auto&& expr) {
                   [this, expr_id, i, q, expr,
                    n_dof_loc]<std::size_t... d>(std::index_sequence<d...>) {
                     ((this->m_rhs(i * s_n_blocks + d, expr_id) +=
                       expr->template evaluate<UNDEF, d>(
                           this->m_fe_values, -1, i, q) *
                       this->m_fe_values.weights()[q]),
                      ...);
                   }(std::make_index_sequence<s_n_blocks>{});
                   expr_id++;
                 }(exprs)),
                 ...);
              },
              non_bilinear_fe_expression);
        }
      }
    }
    if constexpr (FeType::needBasisScaling()) {
      const auto& mapping = this->m_cell_manager.getMapping(this->m_cell_id);
      const double scaling = std::sqrt(mapping->jacobianDet({}));
      this->m_rhs *= scaling;
    }
  }

  void updateQptsAndMappingForThisAndNeigh(
      const auto& face_subsimplexes,
      const auto& simplexification_pts,
      index_t k) {
    auto& cell = this->getCell(this->m_cell_id);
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
    this->m_fe_values.evalOnReferenceFrame(
        this->m_fe_space.getBasisFast(), m_qrule_bndry_d);
    // set the normal, needed to use the Nanson rule
    const auto normal = cell.normals().col(this->m_face_id);
    this->m_fe_values.setFaceNormal(normal);
    auto bnd_mapping = *(this->m_mapping);
    // transformation area of quadrature for sub-simplex
    // the new area divided by the reference area i.e.
    // the measure of orthogonal simplex in [0, 1]^(dim - 1)
    constexpr double std_subsimp = 1. / vmath::factorial(dim - 1);
    const double subsimplex_jdet = vmath::area(jacobian) / std_subsimp;
    // nanson rule
    // ||JF^-TN||, where F jacobian of ref-to-physic, J is |det(F)|,
    // N unit outer in ref. By expoiting linearity and F is diagonal we have
    // J/||Fn||, where n is the unit normal in physical space.
    // Recall that normals are controvariant
    const double jac_det = this->m_mapping->jacobianDet({});
    const auto jac = this->m_mapping->getJacobian();
    const double nanson = jac_det / jac.cwiseProduct(normal).norm();
    // we just rescale quadrature weights accordingly
    bnd_mapping.setJacobianDet(nanson * subsimplex_jdet);
    this->m_fe_values.evalAndApplyMapping(
        bnd_mapping, this->m_update_flags_face | fe::UpdateWeights);
    // if we need the neigh we need the bounding box of the neigh cell
    // to compute the transformation. This is the composition of three
    // transformations since the cell is in reference configuration:
    // 1. (sub)simplex-to-reference-subsimplex
    // 2. bbox-transformation of the neigh
    // 3. inverse-bbox-tranformation of this cell
    if (this->m_need_neigh_values && this->m_cell_neigh_info.have_neigh) {
      // map reference quadrature nodes to the one in the bounding
      // box inverse bbox -> neigh bbox
      const auto& neigh_mapping = *this->m_cell_manager.getMapping(
          this->m_cell_neigh_info.neigh_cell_id);
      const Eigen::Array<double, dim, 1> compose_jacobian_bbox =
          neigh_mapping.getJacobianInv().array() *
          this->m_mapping->getJacobian().array();
      const Eigen::Array<double, dim, 1> compose_translation_bbox =
          neigh_mapping.getJacobianInv().array() *
              this->m_mapping->getTranslation().array() +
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
      this->m_fe_values.neighValues().evalOnReferenceFrame(
          this->m_fe_space.getBasisFast(), m_qrule_bndry_d);
      this->m_fe_values.neighValues().evalAndApplyMapping(
          neigh_mapping, this->m_update_flags_face);
    }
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
            Eigen::Map<Eigen::MatrixXd> curr_integral =
                this->getCurrFaceIntegral(expr, expr_id);
            if (!curr_integral.size()) {
              return;
            }

            [&]<std::size_t... d>(std::index_sequence<d...>) {
              (
                  [&]() {
                    for (uint32_t q = 0; q < n_q_nodes_subsimplex; ++q) {
                      const double dx = this->m_fe_values.weights()[q];
                      for (uint32_t i = 0; i < n_dof_loc; ++i) {
                        for (uint32_t j = 0; j < n_dof_loc; ++j) {
                          constexpr auto bi = d % s_n_blocks;
                          constexpr auto bj = d / s_n_blocks;
                          curr_integral(
                              i * s_n_blocks + bi, j * s_n_blocks + bj) +=
                              expr->template evaluate<bi, bj>(
                                  this->m_fe_values, i, j, q) *
                              dx;
                        }
                      }
                    }
                  }(),
                  ...);
            }(std::make_index_sequence<s_n_blocks * s_n_blocks>{});
          });
    }
    if constexpr (s_n_face_expr_linear) {
      constexpr auto UNDEF = static_cast<std::size_t>(-1);
      vutils::for_each_idxed(
          non_bilinear_fe_expression,
          [this, n_q_nodes_subsimplex, n_dof_loc](
              const auto& expr, Eigen::Index expr_id) {
            // the fe expression might want to skip a face
            // e.g. for Dirichlet boundary conditions
            if (!expr->precompute(
                    this->m_fe_values, this->m_cell_manager.getCells())) {
              return;
            }

            [&]<std::size_t... d>(std::index_sequence<d...>) {
              (
                  [&]() {
                    for (uint32_t q = 0; q < n_q_nodes_subsimplex; ++q) {
                      const double dx = this->m_fe_values.weights()[q];
                      for (uint32_t j = 0; j < n_dof_loc; ++j) {
                        this->m_face_rhs(j * s_n_blocks + d, expr_id) +=
                            expr->template evaluate<UNDEF, d>(
                                this->m_fe_values, -1, j, q) *
                            dx;
                      }
                    }
                  }(),
                  ...);
            }(std::make_index_sequence<s_n_blocks>{});
          });
    }
  }

  std::shared_ptr<qrule::QuadratureRule<double, dim>> m_qrule_d_ref = nullptr;
  qrule::QuadratureRule<double, dim> m_qrule_d;
  std::shared_ptr<qrule::QuadratureRule<double, dim - 1>> m_qrule_bndry_d_ref =
      nullptr;
  qrule::QuadratureRule<double, dim> m_qrule_bndry_d;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
