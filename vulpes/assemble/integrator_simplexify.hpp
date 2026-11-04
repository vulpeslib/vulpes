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

// Author: Francesco Daniele <francesco.daniele@polimi.it>
// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_

#include <algorithm>
#include <iostream>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace assemble {

/**
 * @brief Integrator that simplexifies cells and integrates weak forms on them.
 *
 * The `WeakFormIntegratorSimplexify` class extends `WeakFormIntegratorBase`
 * and provides an integration algorithm that:
 *  - subdivides a possibly non-simplex cell into simplexes (via
 * geometry::Simplexify),
 *  - maps quadrature points from a reference simplex to each physical simplex,
 *  - evaluates finite-element basis and expressions at quadrature points,
 *  - accumulates volume and boundary integrals into local element matrices /
 * vectors.
 *
 * The strategy avoids requiring the mesh cells themselves to be simplexes by
 * working on the simplex subdivision explicitly. Boundary integrals are handled
 * similarly by subdividing faces into lower-dimensional simplexes (edges in 2D,
 * triangles in 3D).
 *
 * The integrator therefore:
 * 1. computes the affine map \f$A_\ell,b_\ell\f$ for each simplex,
 * 2. rescales quadrature weights by \f$|\det(A_\ell)|\f$,
 * 3. evaluates FE basis and expressions at mapped quadrature points,
 * 4. accumulates contributions into bilinear forms (matrices) and linear
 *    functionals (rhs) using provided block structure (s_n_blocks).
 *
 * @tparam MeshType mesh type providing `index_t`, `self_dim`, cells, etc.
 * @tparam FeExpressionTuple tuple of expressions for volume integrals.
 * @tparam FeExpressionFaceTuple tuple of expressions for face integrals.
 */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorSimplexify : public WeakFormIntegratorBase<
                                         MeshType,
                                         FeExpressionTuple,
                                         FeExpressionFaceTuple> {
 public:
  /// Index type taken from the MeshType.
  using index_t = typename MeshType::index_t;

  /// Base class alias.
  using WeakFormIntegratorBaseType = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTuple,
      FeExpressionFaceTuple>;

  /// Spatial dimension of the mesh (compile-time).
  static inline constexpr std::size_t dim = MeshType::self_dim;

  /// Number of expressions (compile-time constants forwarded from base).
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

  /// Number of blocks used by the FE space (used for assembling block
  /// matrices).
  static inline constexpr index_t s_n_blocks =
      WeakFormIntegratorBaseType::nblocks;

  /// Finite element type alias (from base).
  using FeType = WeakFormIntegratorBaseType::FeType;

  /// Cell type alias with compile-time dimension.
  using CellType = geometry::Cell<dim, double, index_t>;

  /// Mapping type deduced from the FE type's `getMapping`.
  using MappingType = std::decay_t<decltype(FeType::getMapping(CellType{}))>;

  /**
   * @brief Construct the simplexifying integrator.
   *
   * Caches quadrature rules (volume and boundary) for the requested orders.
   *
   * @param mesh Mesh (const ref) used by the base integrator.
   * @param cell_manager CellManager instance managing cell mappings.
   * @param fe_expression Tuple of FE expressions for volume integrals.
   * @param fe_expression_face Tuple of FE expressions for face integrals
   * (optional).
   */
  WeakFormIntegratorSimplexify(
      const MeshType& mesh,
      CellManager<MeshType, FeType>& cell_manager,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face =
          FeExpressionFaceTuple{});

  /**
   * @brief Perform integration for a single cell.
   *
   * This method:
   *  - preallocates storage for the current cell,
   *  - simplexifies the current cell (and optionally its boundary),
   *  - loops over simplexes computing volume integrals,
   *  - loops over faces and their subsimplexes computing boundary integrals,
   *  - applies basis scaling at the end.
   *
   * @param cell_id local id of the cell to integrate.
   */
  void integrate(index_t cell_id) override;

  /// Keeps, per local cell, the simplexification and the reference-frame
  /// tables of its quadrature (sub)simplexes, so that integrating a cell again
  /// skips their computation. Memory grows with the cells integrated. Tables
  /// that do not match the current basis or quadrature size are rebuilt, but a
  /// moved or changed mesh is not detected: call again to drop the cache.
  void setCellCache(bool enable) {
    m_cell_cache_enabled = enable;
    m_cell_cache.clear();
  }

 protected:
  struct CellCache {
    std::unique_ptr<geometry::Simplexify<dim>> simplexification;
    std::vector<typename fe::FeValues<dim>::ReferenceTables> tables;
  };

  // evalOnReferenceFrame, served by the cache of the current cell if enabled
  template <typename QRule>
  void evalReferenceFrame(fe::FeValues<dim>& fe_values, const QRule& qrule) {
    if (!m_curr_cache) {
      fe_values.evalOnReferenceFrame(this->m_fe_space.getBasisFast(), qrule);
      return;
    }
    auto& tables = m_curr_cache->tables;
    const auto& basis = this->m_fe_space.getBasisFast();
    if (m_table_slot >= tables.size()) {
      tables.emplace_back();
    }
    auto& saved = tables[m_table_slot];
    if (saved.basis == &basis &&
        static_cast<std::size_t>(saved.weights.size()) == qrule.nodes.size()) {
      fe_values.loadReferenceFrame(saved);
    } else {
      fe_values.evalOnReferenceFrame(basis, qrule);
      fe_values.saveReferenceFrame(saved);
    }
    ++m_table_slot;
  }

  bool m_cell_cache_enabled = false;
  std::vector<CellCache> m_cell_cache;
  CellCache* m_curr_cache = nullptr;
  std::size_t m_table_slot = 0;

  /**
   * @brief Map quadrature nodes from the reference simplex to physical simplex
   * k.
   *
   * Computes the affine transformation for simplex k using the provided
   * `vertexes` and `simplexes` index array and writes mapped points & rescaled
   * weights into `m_qrule_d`.
   *
   * @tparam SimplexMatrixType matrix-like container type for simplex indices
   * (rows = dim+1).
   * @tparam VertexMatrixType matrix-like container type for vertex coordinates
   * (cols = npoints).
   * @param simplexes column-major container with simplex vertex indices (dim+1
   * x nSimplexes).
   * @param vertexes coordinates of points (dim x nPoints).
   * @param k index of the simplex to map.
   */
  template <typename SimplexMatrixType, typename VertexMatrixType>
  void mapQuadraturePointsToSimplex(
      const SimplexMatrixType& simplexes,
      const VertexMatrixType& vertexes,
      int32_t k);

  /**
   * @brief Integrate the volume (cell interior) over the currently mapped
   * simplex.
   *
   * This method:
   *  - precomputes FE expressions on the reference frame,
   *  - loops over quadrature nodes and local DoF pairs (i, j),
   *  - accumulates bilinear expression contributions into `m_integrals`,
   *  - accumulates linear expression contributions into `m_rhs`.
   *
   * The method relies on `this->m_fe_values` to hold the FE basis evaluations
   * and mapping information for the current simplex mapping.
   */
  void integrateVolumeCell();

  /**
   * @brief Update boundary quadrature points & mappings for the current face
   * subsimplex.
   *
   * Builds the transformation from reference (sub)simplex to the physical
   * subsimplex and updates `m_qrule_bndry_d`, `m_fe_values`, and - if needed -
   * neighbour evaluations (`m_fe_values.neighValues()`).
   *
   * It also applies the Nanson rule to convert reference face measures into
   * physical measures and rescales quadrature weights accordingly.
   *
   * @tparam FaceSubsimplexMatrix matrix-like type holding subsimplex vertex
   * indices.
   * @tparam SimplexPtsMatrix matrix-like type holding simplexification points.
   * @param face_subsimplexes matrix whose columns define subsimplexes on the
   * face.
   * @param simplexification_pts point list used to define subsimplex
   * coordinates.
   * @param k index of the subsimplex for the face.
   */
  template <typename FaceSubsimplexMatrix, typename SimplexPtsMatrix>
  void updateQptsAndMappingForThisAndNeigh(
      const FaceSubsimplexMatrix& face_subsimplexes,
      const SimplexPtsMatrix& simplexification_pts,
      index_t k);

  /**
   * @brief Integrate the boundary contribution on the currently mapped face
   * subsimplex.
   *
   * Uses `m_fe_values` on the face-sub-simplex mapping to evaluate expressions
   * and to accumulate face bilinear contributions into local face integrals
   * and linear contributions into `m_face_rhs`.
   */
  void integrateSurfaceSubcell();

  /**
   * @brief Shared pointer to the (volume) quadrature rule reference (cached).
   *
   * Points reflect the quadrature nodes on the reference simplex; weights are
   * scaled for each simplex when mapping.
   */
  std::shared_ptr<qrule::QuadratureRule<double, dim>> m_qrule_d_ref = nullptr;

  /**
   * @brief Quadrature rule object for volume integrals (mutable, per-simplex).
   *
   * This stores the mapped nodes & weights for the currently active simplex.
   */
  qrule::QuadratureRule<double, dim> m_qrule_d;

  /**
   * @brief Shared pointer to the boundary quadrature rule (reference).
   *
   * This points to the reference rule on a (dim-1)-simplex used to integrate
   * faces.
   */
  std::shared_ptr<qrule::QuadratureRule<double, dim - 1>> m_qrule_bndry_d_ref =
      nullptr;

  /**
   * @brief Quadrature rule object used for face/sub-simplex integration.
   *
   * Although declared as `qrule::QuadratureRule<double, dim>` for uniform
   * storage semantics, it is populated with (dim-1)-dimensional mapped points.
   */
  qrule::QuadratureRule<double, dim> m_qrule_bndry_d;
};

template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
WeakFormIntegratorSimplexify<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::
    WeakFormIntegratorSimplexify(
        const MeshType& mesh,
        CellManager<MeshType, FeType>& cell_manager,
        const FeExpressionTuple& fe_expression,
        const FeExpressionFaceTuple& fe_expression_face)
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

/* integrate method definition */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorSimplexify<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::integrate(index_t cell_id) {
  this->preallocate(cell_id);
  auto& cell = this->getCell(this->m_cell_id, true);

  const bool need_bnd = s_n_face_expr || this->m_need_neigh_values;
  m_curr_cache = nullptr;
  if (m_cell_cache_enabled) {
    if (static_cast<std::size_t>(cell_id) >= m_cell_cache.size()) {
      m_cell_cache.resize(cell_id + 1);
    }
    m_curr_cache = &m_cell_cache[cell_id];
    m_table_slot = 0;
  }
  Profiler::start("integrate::simplexification");
  std::optional<geometry::Simplexify<dim>> local_simplexification;
  const geometry::Simplexify<dim>* simplexification_ptr = nullptr;
  if (m_curr_cache) {
    if (!m_curr_cache->simplexification) {
      m_curr_cache->simplexification =
          std::make_unique<geometry::Simplexify<dim>>(cell, need_bnd);
    }
    simplexification_ptr = m_curr_cache->simplexification.get();
  } else {
    simplexification_ptr = &local_simplexification.emplace(cell, need_bnd);
  }
  const auto& simplexification = *simplexification_ptr;
  Profiler::stop("integrate::simplexification");
  const auto& simplexes = simplexification.getSimplexesList();
  const auto& vertexes = simplexification.getPointList();
  // compute volume integrals
  if constexpr (s_n_expr) {
    // for each simplex
    for (int32_t k = 0; k < simplexification.getNumSimplexes(); ++k) {
      PROFILE(mapQuadraturePointsToSimplex(simplexes, vertexes, k));
      // update evaluations of basis functions and mappings
      evalReferenceFrame(this->m_fe_values, m_qrule_d);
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
      // iterate face sub-simplexification: triangles in 3D, a single line in 2D
      for (index_t k = 0; k < nsubsimplexes; ++k) {
        Profiler::start("integrate::updateQptsAndMappingForThisAndNeigh");
        updateQptsAndMappingForThisAndNeigh(
            face_subsimplexes, simplexification_pts, k);
        Profiler::stop("integrate::updateQptsAndMappingForThisAndNeigh");
        PROFILE(integrateSurfaceSubcell());
      }
    }
  }
  this->applyBasisScaling();
}

/* mapQuadraturePointsToSimplex definition */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
template <typename SimplexMatrixType, typename VertexMatrixType>
void WeakFormIntegratorSimplexify<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::
    mapQuadraturePointsToSimplex(
        const SimplexMatrixType& simplexes,
        const VertexMatrixType& vertexes,
        int32_t k) {
  const std::size_t n_q_nodes_simplex = m_qrule_d.nodes.size();
  const Eigen::Vector<double, dim> translation =
      vertexes.col(simplexes.coeff(0, k));
  Eigen::Matrix<double, dim, dim> jacobian;
  for (std::size_t d = 0; d < dim; ++d) {
    jacobian.col(d) = vertexes.col(simplexes.coeff(d + 1, k)) - translation;
  }
  const double jac_det = std::abs(vmath::determinant(jacobian));
  // map the q nodes to the simplex
  for (std::size_t q = 0; q < n_q_nodes_simplex; ++q) {
    m_qrule_d.nodes[q].weight = m_qrule_d_ref->nodes[q].weight * jac_det;
    const Eigen::Map<const Eigen::Vector<double, dim>> pt_map_src(
        m_qrule_d_ref->nodes[q].point.data());
    Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
        m_qrule_d.nodes[q].point.data());
    pt_map_dst = jacobian * pt_map_src + translation;
  }
}

/* integrateVolumeCell definition */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorSimplexify<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::integrateVolumeCell() {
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
                     (
                         [&]<std::size_t D>() {
                           constexpr auto I = D % s_n_blocks;
                           constexpr auto J = D / s_n_blocks;
                           using EvalType =
                               decltype(expr->template evaluate<J, I>(
                                   this->m_fe_values, j, i, q));
                           if constexpr (!std::is_same_v<EvalType, void>) {
                             this->m_integrals(
                                 i * s_n_blocks + I, j * s_n_blocks + J,
                                 expr_id) +=
                                 expr->template evaluate<J, I>(
                                     this->m_fe_values, j, i, q) *
                                 Jdx;
                           }
                         }.template operator()<d>(),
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
                   (
                       [&]<std::size_t D>() {
                         using EvalType =
                             decltype(expr->template evaluate<UNDEF, D>(
                                 this->m_fe_values, -1, i, q));
                         if constexpr (!std::is_same_v<EvalType, void>) {
                           this->m_rhs(i * s_n_blocks + D, expr_id) +=
                               expr->template evaluate<UNDEF, D>(
                                   this->m_fe_values, -1, i, q) *
                               this->m_fe_values.weights()[q];
                         }
                       }.template operator()<d>(),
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
}

/* updateQptsAndMappingForThisAndNeigh definition */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
template <typename FaceSubsimplexMatrix, typename SimplexPtsMatrix>
void WeakFormIntegratorSimplexify<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::
    updateQptsAndMappingForThisAndNeigh(
        const FaceSubsimplexMatrix& face_subsimplexes,
        const SimplexPtsMatrix& simplexification_pts,
        index_t k) {
  auto& cell = this->getCell(this->m_cell_id);
  const std::size_t n_q_nodes_subsimplex = m_qrule_bndry_d.nodes.size();
  // build the transformation from the reference (sub)simplex to subsimplex
  const Eigen::Vector<int32_t, dim> subsimplex = face_subsimplexes.col(k);
  Eigen::Vector<double, dim> translation =
      simplexification_pts.col(subsimplex[0]);
  Eigen::Matrix<double, dim, dim - 1> jacobian;
  for (std::size_t d = 0; d < dim - 1; ++d) {
    jacobian.col(d) = simplexification_pts.col(subsimplex[d + 1]) - translation;
  }
  // map the q nodes to the simplex
  for (std::size_t q = 0; q < n_q_nodes_subsimplex; ++q) {
    m_qrule_bndry_d.nodes[q].weight = m_qrule_bndry_d_ref->nodes[q].weight;
    const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
        m_qrule_bndry_d_ref->nodes[q].point.data());
    Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
        m_qrule_bndry_d.nodes[q].point.data());
    pt_map_dst = jacobian * pt_map_src + translation;
  }

  // update evaluations and mappings
  evalReferenceFrame(this->m_fe_values, m_qrule_bndry_d);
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
  // N unit outer in ref. By exploiting linearity and F is diagonal we have
  // J/||Fn||, where n is the unit normal in physical space.
  // Recall that normals are contravariant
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
  // For periodic boundaries, a shift in physical coordinates is added
  // before applying the neighbor's inverse transformation (step 3)
  if (this->m_need_neigh_values && this->m_cell_neigh_info.have_neigh) {
    // map reference quadrature nodes to the one in the bounding
    // box inverse bbox -> neigh bbox
    const auto& neigh_mapping =
        *this->m_cell_manager.getMapping(this->m_cell_neigh_info.neigh_cell_id);

    const Eigen::Array<double, dim, 1> compose_jacobian_bbox =
        neigh_mapping.getJacobianInv().array() *
        this->m_mapping->getJacobian().array();

    // Composed translation: current->physical->neighbor with periodic shift
    const Eigen::Array<double, dim, 1> compose_translation_bbox =
        neigh_mapping.getJacobianInv().array() *
            (this->m_mapping->getTranslation().array() +
             this->m_cell_manager.getPeriodicShift(
                 this->m_cell_neigh_info.neigh_cell_id, this->m_cell_id)) +
        neigh_mapping.getTranslationInv().array();

    // map the q nodes to the simplex
    jacobian.array().colwise() *= compose_jacobian_bbox;
    translation =
        compose_jacobian_bbox * translation.array() + compose_translation_bbox;
    for (std::size_t q = 0; q < n_q_nodes_subsimplex; ++q) {
      m_qrule_bndry_d.nodes[q].weight = m_qrule_bndry_d_ref->nodes[q].weight;
      const Eigen::Map<const Eigen::Vector<double, dim - 1>> pt_map_src(
          m_qrule_bndry_d_ref->nodes[q].point.data());
      Eigen::Map<Eigen::Vector<double, dim>> pt_map_dst(
          m_qrule_bndry_d.nodes[q].point.data());
      pt_map_dst = jacobian * pt_map_src + translation;
    }
    // compute updated evaluation for the neigh
    evalReferenceFrame(this->m_fe_values.neighValues(), m_qrule_bndry_d);
    this->m_fe_values.neighValues().evalAndApplyMapping(
        neigh_mapping, this->m_update_flags_face);
  }
}

/* integrateSurfaceSubcell definition */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple>
void WeakFormIntegratorSimplexify<
    MeshType,
    FeExpressionTuple,
    FeExpressionFaceTuple>::integrateSurfaceSubcell() {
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
                    const double Jdx = this->m_fe_values.weights()[q];
                    for (uint32_t i = 0; i < n_dof_loc; ++i) {
                      for (uint32_t j = 0; j < n_dof_loc; ++j) {
                        constexpr auto I = d % s_n_blocks;
                        constexpr auto J = d / s_n_blocks;
                        using EvalType = decltype(expr->template evaluate<J, I>(
                            this->m_fe_values, j, i, q));
                        if constexpr (!std::is_same_v<EvalType, void>) {
                          curr_integral(
                              i * s_n_blocks + I, j * s_n_blocks + J) +=
                              expr->template evaluate<J, I>(
                                  this->m_fe_values, j, i, q) *
                              Jdx;
                        }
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
          // getCurrFaceRhs handles: have_neigh guard, precompute, and routing
          // to m_face_rhs_neigh (neigh test fn) or m_face_rhs (local test fn).
          // For non-neigh exprs the returned map is a view into the same column
          // of m_face_rhs as the old direct write, so behavior is unchanged.
          Eigen::Map<Eigen::VectorXd> curr_rhs =
              this->getCurrFaceRhs(expr, expr_id);
          if (!curr_rhs.size()) {
            return;
          }

          [&]<std::size_t... d>(std::index_sequence<d...>) {
            (
                [&]<std::size_t D>() {
                  using EvalType = decltype(expr->template evaluate<UNDEF, D>(
                      this->m_fe_values, -1, 0, 0));
                  if constexpr (!std::is_same_v<EvalType, void>) {
                    for (uint32_t q = 0; q < n_q_nodes_subsimplex; ++q) {
                      const double dx = this->m_fe_values.weights()[q];
                      for (uint32_t i = 0; i < n_dof_loc; ++i) {
                        curr_rhs(i * s_n_blocks + D) +=
                            expr->template evaluate<UNDEF, D>(
                                this->m_fe_values, -1, i, q) *
                            dx;
                      }
                    }
                  }
                }.template operator()<d>(),
                ...);
          }(std::make_index_sequence<s_n_blocks>{});
        });
  }
}

/**
 * @brief Specialized integrator for scalar expressions using simplification.
 *
 * This class integrates scalar FE expressions (e.g., f(x), (u_h - u_exact)^2)
 * directly at quadrature points. It reuses the simplification and quadrature
 * infrastructure from WeakFormIntegratorSimplexify but evaluates expressions as
 * pure scalars instead of assembling weak forms.
 *
 * Structure mirrors WeakFormIntegratorSimplexify:
 * - Simplifies cells into simplexes
 * - Maps quadrature points with proper Jacobian scaling
 * - Evaluates expressions at quadrature points
 * - Accumulates integral = sum_q expr(q) * weight(q)
 *
 */
template <typename MeshType, typename FeSpaceType, typename ExprType>
class ScalarExpressionIntegrator {
 public:
  using index_t = typename MeshType::index_t;
  static constexpr std::size_t Dim = MeshType::self_dim;

  /**
   * @brief Construct scalar integrator
   * @param mesh The computational mesh
   * @param cell_manager CellManager with FE space and mappings
   * @param expression The scalar expression to integrate
   * @param quadrature_order Polynomial degree integrated exactly by the simplex
   * rule; defaults to 1 + expression.computeOrder()
   */
  ScalarExpressionIntegrator(
      const MeshType& mesh,
      CellManager<MeshType, FeSpaceType>& cell_manager,
      const ExprType& expression,
      std::optional<uint32_t> quadrature_order = std::nullopt)
      : m_mesh(mesh),
        m_cell_manager(cell_manager),
        m_expression(expression),
        m_quadrature_order(quadrature_order.value_or(
            static_cast<uint32_t>(1 + expression.computeOrder()))),
        m_qrule_ref(qrule::QuadratureLibrary<Dim, double>::getRule(
            qrule::QuadratureElemType::Simplex, m_quadrature_order)) {}

  /**
   * @brief Integrate the scalar expression over the entire domain
   * @return The integral of the expression over all cells and simplices
   */
  double integrate() {
    double integral = 0.0;
    const index_t n_cells = [&] {
      if constexpr (MeshType::parallel()) {
        return m_mesh.nLocEntity(Dim);
      } else {
        return m_mesh.nEntity(Dim);
      }
    }();

    // Loop over all cells
    for (index_t cell_id = 0; cell_id < n_cells; ++cell_id) {
      integral += integrateCell(cell_id);
    }

    return integral;
  }

  /**
   * @brief Integrate the scalar expression over one local cell
   * @param cell_id Local index of the cell
   * @return The integral over the simplices of the cell
   */
  double integrateCell(index_t cell_id) {
    double cell_integral = 0.0;

    const auto& cell = m_cell_manager.getCell(cell_id);

    // Simplexify cell (polygons -> simplices)
    geometry::Simplexify<Dim> simplexification(
        cell, false);  // no boundary needed
    const auto& simplexes = simplexification.getSimplexesList();
    const auto& vertexes = simplexification.getPointList();

    // Get mapping and FE space for this cell
    const auto& mapping = *m_cell_manager.getMapping(cell_id);
    const auto& fe_space = m_cell_manager.getFeSpace();

    // Integrate over each simplex
    for (int32_t k = 0; k < simplexification.getNumSimplexes(); ++k) {
      cell_integral += integrateSimplexDirect(
          cell_id, k, simplexes, vertexes, mapping, fe_space);
    }

    return cell_integral;
  }

 private:
  const MeshType& m_mesh;
  CellManager<MeshType, FeSpaceType>& m_cell_manager;
  const ExprType& m_expression;
  uint32_t m_quadrature_order;
  std::shared_ptr<qrule::QuadratureRule<double, Dim>> m_qrule_ref;

  /**
   * @brief Integrate expression over a single simplex using quadrature
   */
  double integrateSimplexDirect(
      index_t cell_id,
      int32_t simplex_id,
      const Eigen::MatrixXi& simplexes,
      const Eigen::MatrixXd& vertexes,
      const auto& mapping,
      const auto& fe_space) {
    double simplex_integral = 0.0;

    qrule::QuadratureRule<double, Dim> qrule = *m_qrule_ref;

    mapQPointsToPhysicalSimplex(qrule, simplexes, vertexes, simplex_id);

    fe::FeValues<Dim> fe_values;
    fe_values.setCellId(cell_id);
    if constexpr (std::decay_t<decltype(fe_space)>::needBasisScaling()) {
      fe_values.setBasisScaling(std::sqrt(mapping.jacobianDet({})));
    }
    fe_values.evalOnReferenceFrame(fe_space.getBasisFast(), qrule);

    // Compute update flags needed by the expression
    // This ensures coordinate systems are properly synchronized for all
    // sub-expressions
    fe::UpdateFlagsType update_flags = m_expression.computeUpdateFlags();
    fe_values.evalAndApplyMapping(mapping, update_flags | fe::UpdateWeights);

    // Precompute expression
    m_expression.precompute(fe_values, m_cell_manager.getCells());

    // Accumulate integral - like integrateVolumeCell but WITHOUT basis loops
    // For pure scalar integration: template <0,0> for scalar component,
    // but pass -1 for both trial and test basis indices (no basis functions)
    const std::size_t n_q_nodes = qrule.nodes.size();
    for (std::size_t q = 0; q < n_q_nodes; ++q) {
      const double Jdx = fe_values.weights()[q];
      // Scalar expression: no trial function (-1), no test function (-1)
      double expr_value =
          m_expression.template evaluate<0, 0>(fe_values, -1, -1, q);
      simplex_integral += expr_value * Jdx;
    }

    return simplex_integral;
  }

  /**
   * @brief Map quadrature points from reference simplex to physical simplex
   * Direct copy of logic from
   * WeakFormIntegratorSimplexify::mapQuadraturePointsToSimplex
   */
  void mapQPointsToPhysicalSimplex(
      qrule::QuadratureRule<double, Dim>& qrule,
      const Eigen::MatrixXi& simplexes,
      const Eigen::MatrixXd& vertexes,
      int32_t k) {
    const std::size_t n_q_nodes = qrule.nodes.size();

    // Extract simplex vertex positions
    const Eigen::Vector<double, Dim> translation =
        vertexes.col(simplexes.coeff(0, k));
    Eigen::Matrix<double, Dim, Dim> jacobian;
    for (std::size_t d = 0; d < Dim; ++d) {
      jacobian.col(d) = vertexes.col(simplexes.coeff(d + 1, k)) - translation;
    }
    const double jac_det = std::abs(vmath::determinant(jacobian));

    // Map quadrature points and scale weights by Jacobian determinant
    for (std::size_t q = 0; q < n_q_nodes; ++q) {
      qrule.nodes[q].weight = m_qrule_ref->nodes[q].weight * jac_det;
      const Eigen::Map<const Eigen::Vector<double, Dim>> pt_map_src(
          m_qrule_ref->nodes[q].point.data());
      Eigen::Map<Eigen::Vector<double, Dim>> pt_map_dst(
          qrule.nodes[q].point.data());
      pt_map_dst = jacobian * pt_map_src + translation;
    }
  }
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
