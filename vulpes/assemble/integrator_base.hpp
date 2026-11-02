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

// Author: Matteo Caldana <matteo.caldana@polimi.it>
// Author: Pedro Peixoto <ppeixoto@usp.br>

#ifndef VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

#include <unsupported/Eigen/CXX11/Tensor>

#include "vulpes/assemble/cell_manager.hpp"
#include "vulpes/assemble/integrator_traits.hpp"
#include "vulpes/fe/fe_expression.hpp"
#include "vulpes/fe/fe_values.hpp"
#include "vulpes/geometry/mesh.hpp"
#include "vulpes/utils/profiler.hpp"

namespace vulpes {
namespace assemble {

/**
 * @brief Base class for weak form integrators
 * @tparam MeshType Type of the mesh
 * @tparam FeExpressionTuple Tuple of finite element expressions
 * @tparam FeExpressionFaceTuple Tuple of finite element expressions on the
 * faces
 *
 * The weak form integrator base class provides the common functionality for
 * weak form integrators, such as managing the finite element expressions,
 * computing update flags, and handling the integration process. It also
 * manages the storage of integrals and right-hand side contributions.
 */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorBase {
  static_assert(
      internal::is_tuple_of_fe_expr_pointers_v<FeExpressionTuple>,
      "fe_expression must be a tuple of pointer to FeExpression");
  static_assert(
      internal::is_tuple_of_fe_expr_pointers_v<FeExpressionFaceTuple>,
      "fe_expression_face must be a tuple of pointer to FeExpression");

 public:
  using index_t = typename MeshType::index_t;
  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;
  /// total number of expression integrated inside the cell
  static inline constexpr index_t s_n_expr =
      std::tuple_size<FeExpressionTuple>{};
  /// total number of expression integrated on the boundary of the cell
  static inline constexpr index_t s_n_face_expr =
      std::tuple_size<FeExpressionFaceTuple>{};

  using FeExpressionTupleBilinear =
      decltype(internal::split_expression_tuple(FeExpressionTuple{}).first);
  using FeExpressionTupleLinear =
      decltype(internal::split_expression_tuple(FeExpressionTuple{}).second);
  /// total number of bilinear expression integrated inside the cell
  static inline constexpr index_t s_n_expr_bilinear =
      std::tuple_size<FeExpressionTupleBilinear>{};
  /// total number of linear expression integrated inside the cell
  static inline constexpr index_t s_n_expr_linear =
      std::tuple_size<FeExpressionTupleLinear>{};

  using FeExpressionTupleFaceBilinear =
      decltype(internal::split_expression_tuple(FeExpressionFaceTuple{}).first);
  using FeExpressionTupleFaceLinear =
      decltype(internal::split_expression_tuple(FeExpressionFaceTuple{})
                   .second);
  /// total number of bilinear expression integrated on the boundary of the cell
  static inline constexpr index_t s_n_face_expr_bilinear =
      std::tuple_size<FeExpressionTupleFaceBilinear>{};
  /// total number of linear expression integrated on the boundary of the cell
  static inline constexpr index_t s_n_face_expr_linear =
      std::tuple_size<FeExpressionTupleFaceLinear>{};

  static inline constexpr std::size_t dim = MeshType::self_dim;
  using CellType = geometry::Cell<dim, double, index_t>;
  using MappingType = std::decay_t<decltype(FeType::getMapping(CellType{}))>;

  /// @brief Number of vector blocks in the system, e.g. for a scalar problem is
  /// 1, for an elasticity problem is dim (2 or 3)
  static inline constexpr uint32_t nblocks =
      std::remove_pointer_t<
          std::tuple_element_t<0, FeExpressionTuple>>::k_index_end -
      std::remove_pointer_t<
          std::tuple_element_t<0, FeExpressionTuple>>::k_index_begin;

  /**
   * @brief Construct a new Weak Form Integrator Base object
   * @param mesh The mesh to integrate over
   * @param cell_manager The cell manager to use
   * @param fe_expression Tuple of finite element expressions to compute the
   * volume integrals
   * @param fe_expression_face Tuple of finite element expressions to compute
   * the face integrals
   */
  WeakFormIntegratorBase(
      const MeshType& mesh,
      CellManager<MeshType, FeType>& cell_manager,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face)
      : m_mesh(mesh),
        m_cell_manager(cell_manager),
        m_fe_expression(fe_expression),
        m_fe_expression_face(fe_expression_face),
        m_fe_space(std::get<0>(fe_expression)->feSpace()) {
    // the projected fields do not change while one cell is integrated, so
    // expression leaves may reuse values computed for the same stamp
    m_fe_values.setStampEnabled(true);
    const uint32_t n_dof_loc = m_fe_space.getBasis().size();
    m_integrals.resize(
        n_dof_loc * nblocks, n_dof_loc * nblocks, s_n_expr_bilinear);
    m_rhs.resize(n_dof_loc * nblocks, s_n_expr_linear);
    m_face_integrals.resize(
        n_dof_loc * nblocks, n_dof_loc * nblocks, s_n_face_expr_bilinear);
    m_face_rhs.resize(n_dof_loc * nblocks, s_n_face_expr_linear);
    using index_t = typename MeshType::index_t;
    index_t n_max_neigh = 0;
    for (index_t cid = 0; cid < mesh.getDualMap().size(); ++cid) {
      n_max_neigh = std::max(n_max_neigh, mesh.getDualMap()[cid].size());
    }
    m_face_integrals_neigh.resize(
        n_dof_loc * nblocks, n_dof_loc * nblocks, s_n_face_expr, n_max_neigh);
    m_face_rhs_neigh.resize(n_dof_loc * nblocks, s_n_face_expr, n_max_neigh);
    computeMaxOrder();
    computeUpdateFlags();
    buildWeakFormPointerTable();
  }
  virtual ~WeakFormIntegratorBase() = default;

  /**
   * @brief Integrate the weak form over a cell
   * @param cell_id Cell id of the considered cell in mesh (local MPI)
   * enumeration
   */
  virtual void integrate(index_t cell_id) = 0;

  /**
   * @brief Compute the update flags indicating the values to be updated for
   * each cell in the FEValues
   */
  void computeUpdateFlags() {
    if constexpr (s_n_expr) {
      m_update_flags |= std::apply(
          [](const auto&... expr) {
            return (expr->computeUpdateFlags() | ...);
          },
          m_fe_expression);
    }
    if constexpr (s_n_face_expr) {
      m_update_flags_face |= std::apply(
          [](const auto&... expr) {
            return (expr->computeUpdateFlags() | ...);
          },
          m_fe_expression_face);
    }
  }

  /**
   * @brief Compute the maximum polynomial order among all finite element
   * expressions.
   *
   * @note This is needed to choose the right quadrature rule or the order of
   * monomial up to which we need to use the quadrature free algorithm.
   */
  void computeMaxOrder() {
    m_order = 1;
    m_order_face = 1;
    if constexpr (s_n_expr) {
      m_order += std::apply(
          [](const auto&... expr) {
            return std::max({expr->computeOrder()...});
          },
          m_fe_expression);
    }
    if constexpr (s_n_face_expr) {
      m_order_face += std::apply(
          [](const auto&... expr) {
            return std::max({expr->computeOrder()...});
          },
          m_fe_expression_face);
    }
  }

  /**
   * @brief Get the cell object for a given cell id
   * @param cell_id Cell id of the considered cell in mesh (local MPI)
   * enumeration
   * @param update_mapping If true, update the internal mapping pointer to the
   * mapping of the current cell
   * @return The cell object corresponding to the given cell id
   */
  const CellType& getCell(index_t cell_id, bool update_mapping = false) {
    const auto& cell = m_cell_manager.getCell(cell_id);
    if (update_mapping) {
      m_mapping = m_cell_manager.getMapping(cell_id).get();
      if constexpr (FeType::needBasisScaling()) {
        m_fe_values.setBasisScaling(std::sqrt(m_mapping->jacobianDet({})));
      }
    }
    return cell;
  }

  /**
   * @brief Resize the internal storage of local integrals (matrices) to fit the
   * number of finite element expressions taking into account which expressions
   * are computed on the faces and which in the volume, and which expressions
   * are bilinear or linear.
   */
  void preallocate(index_t cell_id) {
    m_integrals.setZero();
    m_rhs.setZero();
    m_need_neigh_cell = (m_update_flags_face & fe::UpdateNeighborCell) ||
                        (m_update_flags_face & fe::UpdateNeighborValues);
    m_need_neigh_values = m_update_flags_face & fe::UpdateNeighborValues;
    if (m_need_neigh_cell) {
      m_fe_values.createNeighValues();
    }
    m_cell_id = cell_id;
    m_fe_values.setCellId(m_cell_id);
    if constexpr (s_n_face_expr) {
      m_face_integrals.setZero();
      m_face_rhs.setZero();
    }
    m_face_integrals_neigh.setZero();
    m_face_rhs_neigh.setZero();
  }

  /**
   * @brief Find the neighboring cell across the current (local) face
   * (m_face_id) and set up the ids for the neighbor `FEValues` if needed.
   */
  void findCellNeigh() {
    m_fe_values.setFaceId(m_face_id);
    // `findCellNeigh` builds the neighbor if we ask for it
    // so we call it only if we need it
    if (m_need_neigh_cell) {
      m_cell_neigh_info = m_cell_manager.findCellNeigh(m_cell_id, m_face_id);
      if (m_cell_neigh_info.have_neigh) {
        auto& neigh_fe_values = m_fe_values.neighValues();
        neigh_fe_values.setCellId(m_cell_neigh_info.neigh_cell_id);
        neigh_fe_values.setFaceId(m_cell_neigh_info.loc_neigh_face_id);
        getCell(m_cell_neigh_info.neigh_cell_id);
        if constexpr (FeType::needBasisScaling()) {
          neigh_fe_values.setBasisScaling(std::sqrt(
              m_cell_manager.getMapping(m_cell_neigh_info.neigh_cell_id)
                  ->jacobianDet({})));
        }
      }
    } else {
      m_cell_neigh_info = decltype(m_cell_neigh_info){};
    }
    m_fe_values.setHasFaceNeigh(m_cell_neigh_info.have_neigh);
  }

  /**
   * @brief Apply the basis scaling to the integrals and right-hand side
   * contributions if needed.
   *
   * This method checks if the finite element type requires basis scaling.
   * If so, it computes the scaling factors based on the Jacobian determinant
   * of the mapping and applies them to the stored integrals and right-hand
   * side contributions.
   */
  void applyBasisScaling() {
    if constexpr (FeType::needBasisScaling()) {
      const auto& mapping = m_cell_manager.getMapping(m_cell_id);
      const double scaling2 = mapping->jacobianDet({});
      const double scaling = std::sqrt(scaling2);

      m_rhs /= scaling;
      Eigen::Map<Eigen::Vector<double, -1>> integrals_map(
          m_integrals.data(), m_integrals.size());
      integrals_map /= scaling2;

      m_face_rhs /= scaling;
      Eigen::Map<Eigen::Vector<double, -1>> face_integrals_map(
          m_face_integrals.data(), m_face_integrals.size());
      face_integrals_map /= scaling2;

      const auto n_neigh =
          m_need_neigh_cell ? m_mesh.getDualMap()[m_cell_id].size() : 0;
      for (index_t ni = 0; ni < n_neigh; ++ni) {
        const auto neigh_cell_id = m_mesh.getDualMap()[m_cell_id][ni];
        const auto& neigh_map = m_cell_manager.getMapping(neigh_cell_id);
        const double neigh_scaling = std::sqrt(neigh_map->jacobianDet({}));
        Eigen::Map<Eigen::Vector<double, -1>> face_integrals_neigh_map(
            &m_face_integrals_neigh(0, 0, 0, ni), m_face_integrals.size());
        face_integrals_neigh_map /= (scaling * neigh_scaling);
        Eigen::Map<Eigen::Vector<double, -1>> face_rhs_neigh_map(
            &m_face_rhs_neigh(0, 0, ni),
            m_face_rhs_neigh.dimension(0) * m_face_rhs_neigh.dimension(1));
        face_rhs_neigh_map /= neigh_scaling;
      }
    }
  }

  /**
   * @brief Get a map to the data corresponding to the face integral for the
   * current cell and face being integrated. The data is a raw buffer that
   * points to the correct location in the internal storage.
   *
   * This method returns an Eigen::Map to the face integral matrix for the
   * current cell and face being integrated. It takes into account whether the
   * finite element expression requires neighbor values and whether a neighbor
   * cell exists.
   *
   * @param expr Pointer to the finite element expression for which to get the
   * face integral.
   * @param expr_id Index of the finite element expression in the tuple.
   * @return Eigen::Map<Eigen::MatrixXd> Map to the face integral matrix. If
   * there is no neighbor cell when needed, returns a null map.
   *
   * @warning The integral is not yet computed
   */
  Eigen::Map<Eigen::MatrixXd> getCurrFaceIntegral(
      const auto& expr, Eigen::Index expr_id) {
    static double s_dummy_mat = 0.0;
    const bool expr_need_neigh =
        expr->computeUpdateFlags() & fe::UpdateNeighborValues;
    if (expr_need_neigh && (!m_cell_neigh_info.have_neigh)) {
      return Eigen::Map<Eigen::MatrixXd>{&s_dummy_mat, 0, 0};
    }
    // the fe expression might want to skip a face
    // e.g. for Dirichlet boundary conditions
    if (!expr->precompute(m_fe_values, m_cell_manager.getCells())) {
      return Eigen::Map<Eigen::MatrixXd>{&s_dummy_mat, 0, 0};
    }
    double* data_ptr =
        expr_need_neigh
            ? &m_face_integrals_neigh(
                  0, 0, expr_id, m_cell_neigh_info.loc_neigh_cell_id)
            : &m_face_integrals(0, 0, expr_id);
    const Eigen::Index n_dof_loc = m_fe_space.getBasis().size();
    return Eigen::Map<Eigen::MatrixXd>{
        data_ptr, n_dof_loc * nblocks, n_dof_loc * nblocks};
  }

  /**
   * @brief Get a map to the rhs vector for the current face and expression.
   *
   * Returns a writable Eigen::Map into the correct per-neighbor slot of
   * m_face_rhs_neigh (when the expression uses fe::neigh values) or into the
   * flat m_face_rhs column (otherwise). Returns a null map (size 0) when a
   * neighbor is required but absent, or when precompute() rejects this face.
   *
   * @param expr Pointer to the linear face expression.
   * @param expr_id Index of this expression in the linear face tuple.
   * @return Eigen::Map<Eigen::VectorXd> into the appropriate storage.
   */
  Eigen::Map<Eigen::VectorXd> getCurrFaceRhs(
      const auto& expr, Eigen::Index expr_id) {
    static double s_dummy_vec = 0.0;
    const bool expr_need_neigh =
        expr->computeUpdateFlags() & fe::UpdateNeighborValues;
    if (expr_need_neigh && (!m_cell_neigh_info.have_neigh)) {
      return Eigen::Map<Eigen::VectorXd>{&s_dummy_vec, 0};
    }
    if (!expr->precompute(m_fe_values, m_cell_manager.getCells())) {
      return Eigen::Map<Eigen::VectorXd>{&s_dummy_vec, 0};
    }
    const Eigen::Index n_dof_loc = m_fe_space.getBasis().size();
    double* data_ptr =
        expr_need_neigh
            ? &m_face_rhs_neigh(0, expr_id, m_cell_neigh_info.loc_neigh_cell_id)
            : &m_face_rhs(0, expr_id);
    return Eigen::Map<Eigen::VectorXd>{data_ptr, n_dof_loc * nblocks};
  }

  /**
   * @brief Build a lookup table that maps finite element expression pointers
   * to their corresponding data storage locations for integrals and right-hand
   * side contributions.
   *
   * This method populates an unordered map that associates each finite
   * element expression pointer with a pointer to its corresponding data
   * storage location in the internal tensors and matrices. It ensures that
   * each expression is uniquely mapped and checks for duplicates, reporting an
   * error if the same expression is used more than once.
   */
  void buildWeakFormPointerTable() {
    const auto check = [](auto it_inserted) {
      const auto [it, inserted] = it_inserted;
      if (!inserted) {
        throw std::logic_error(
            "the same weak form is used twice in one integrator");
      }
    };
    auto [bilinear_fe_expression, non_bilinear_fe_expression] =
        internal::split_expression_tuple(m_fe_expression);
    vutils::for_each_idxed(
        bilinear_fe_expression,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          check(m_wf_ptr_table.emplace(
              static_cast<void*>(expr_ptr), &m_integrals(0, 0, expr_id)));
        });
    vutils::for_each_idxed(
        non_bilinear_fe_expression,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          check(m_wf_ptr_table.emplace(
              static_cast<void*>(expr_ptr), &m_rhs(0, expr_id)));
        });
    auto [bilinear_fe_expression_face, non_bilinear_fe_expression_face] =
        internal::split_expression_tuple(m_fe_expression_face);
    vutils::for_each_idxed(
        bilinear_fe_expression_face,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          const bool expr_need_neigh =
              expr_ptr->computeUpdateFlags() & fe::UpdateNeighborValues;
          if (expr_need_neigh) {
            check(m_wf_ptr_table.emplace(
                static_cast<void*>(expr_ptr),
                &m_face_integrals_neigh(0, 0, expr_id, 0)));
          } else {
            check(m_wf_ptr_table.emplace(
                static_cast<void*>(expr_ptr),
                &m_face_integrals(0, 0, expr_id)));
          }
        });
    vutils::for_each_idxed(
        non_bilinear_fe_expression_face,
        [this, &check](auto expr_ptr, Eigen::Index expr_id) {
          const bool expr_need_neigh =
              expr_ptr->computeUpdateFlags() & fe::UpdateNeighborValues;
          if (expr_need_neigh) {
            check(m_wf_ptr_table.emplace(
                static_cast<void*>(expr_ptr),
                &m_face_rhs_neigh(0, expr_id, 0)));
          } else {
            check(m_wf_ptr_table.emplace(
                static_cast<void*>(expr_ptr), &m_face_rhs(0, expr_id)));
          }
        });
  }

  /// @brief Get a const reference to the (bilinear) volume integrals buffer
  const auto& getIntegrals() const { return m_integrals; }
  /// @brief Get a const reference to the (linear) volume right-hand side buffer
  const auto& getRhsIntegrals() const { return m_rhs; }
  /// @brief Get a const reference to the (bilinear) face integrals buffer where
  /// both basis functions belong to this cell
  const auto& getFaceIntegrals() const { return m_face_integrals; }
  /// @brief Get a const reference to the (linear) face right-hand side buffer
  const auto& getRhsFaceIntegrals() const { return m_face_rhs; }
  /// @brief Get a const reference to the (bilinear) face integrals buffer where
  /// one basis function belongs to the neighboring cell
  const auto& getFaceIntegralsNeigh() const { return m_face_integrals_neigh; }
  /// @brief Get a const reference to the (linear) face rhs buffer where the
  /// test function belongs to the neighboring cell
  const auto& getRhsFaceIntegralsNeigh() const { return m_face_rhs_neigh; }

  /**
   * @brief Get the integral (matrix or vector) for the current cell.
   *
   * @param wf_ptr Pointer to the finite element expression.
   * @param loc_neigh_id Local neighbor index (>= 0) to retrieve a single
   * per-neighbor slice. Pass the default (-1) to obtain the sum over all
   * neighbors for neigh-test forms, or the flat result for non-neigh forms.
   * @return A zero-copy view of the requested integral (for the
   * non-summed case) or of an internal scratch accumulator (for the summed
   * case). For linear weak forms the result has one column; for bilinear
   * forms it is square. Valid only until the next getIntegral/integrate
   * call on this integrator.
   */
  auto getIntegral(auto wf_ptr, index_t loc_neigh_id = -1) const {
    assert(
        (wf_ptr->computeUpdateFlags() & fe::UpdateNeighborValues) ||
        (loc_neigh_id <= 0));
    constexpr bool is_bilinear =
        std::remove_pointer_t<decltype(wf_ptr)>::is_bilinear == fe::IsBilinear;
    const Eigen::Index n_dof_loc = m_fe_space.getBasis().size();
    const auto nrows = n_dof_loc * nblocks;
    const auto ncols = is_bilinear ? nrows : 1;
    const auto slice_neigh_size = nrows * ncols * s_n_face_expr;
    const double* data = m_wf_ptr_table.at(wf_ptr);
    const bool is_neigh_form =
        (wf_ptr->computeUpdateFlags() & fe::UpdateNeighborValues) != 0;
    if (is_neigh_form && loc_neigh_id < 0) {
      const index_t n_neigh = is_bilinear ? m_face_integrals_neigh.dimension(3)
                                          : m_face_rhs_neigh.dimension(2);
      // Accumulate into a scratch buffer keyed by wf_ptr (rather than a
      // freshly allocated matrix, and rather than one buffer shared by the
      // whole integrator) so the returned view stays zero-copy at the call
      // site while two DIFFERENT neigh-summed forms queried on the same
      // integrator (e.g. compared via a-b) cannot alias one another.
      Eigen::MatrixXd& scratch = m_neigh_sum_scratch[wf_ptr];
      scratch.setZero(nrows, ncols);
      for (index_t ni = 0; ni < n_neigh; ++ni) {
        scratch += Eigen::Map<const Eigen::MatrixXd>{
            data + ni * slice_neigh_size, nrows, ncols};
      }
      return Eigen::Map<const Eigen::MatrixXd>{scratch.data(), nrows, ncols};
    }
    const auto offset = std::max(index_t{0}, loc_neigh_id);
    return Eigen::Map<const Eigen::MatrixXd>{
        data + offset * slice_neigh_size, nrows, ncols};
  }

 protected:
  /// @brief A reference to the underlying mesh
  const MeshType& m_mesh;
  /// @brief The cell manager
  CellManager<MeshType, FeType>& m_cell_manager;
  /// @brief A tuple of pointers to the finite element expressions to compute
  /// the volume integrals
  FeExpressionTuple m_fe_expression;
  /// @brief A tuple of pointers to the finite element expressions to compute
  /// the face integrals
  FeExpressionFaceTuple m_fe_expression_face;
  /// @brief A reference to the finite element space
  const FeType& m_fe_space;
  /// @brief The maximum polynomial order of the finite element expressions
  /// integrated in the volume
  std::size_t m_order = -1;
  /// @brief The maximum polynomial order of the finite element expressions
  /// integrated on the faces
  std::size_t m_order_face = -1;
  /// @brief A map from finite element expression pointers to their
  /// corresponding data storage locations
  std::unordered_map<void*, double*> m_wf_ptr_table;
  /// @brief Scratch buffers reused by getIntegral to accumulate the
  /// sum-over-neighbors case without a fresh heap allocation per call, keyed
  /// per weak-form pointer so two different neigh-summed forms queried on
  /// the same integrator cannot alias each other's result
  mutable std::unordered_map<void*, Eigen::MatrixXd> m_neigh_sum_scratch;
  /// @brief Update flags indicating which values to update in FEValues for the
  /// volume integrals
  fe::UpdateFlagsType m_update_flags = 0;
  /// @brief Update flags indicating which values to update in FEValues for the
  /// face integrals
  fe::UpdateFlagsType m_update_flags_face = 0;
  /// @brief Tensor to store the bilinear volume integrals
  Eigen::Tensor<double, 3> m_integrals;
  /// @brief Matrix to store the linear volume right-hand side contributions
  Eigen::MatrixXd m_rhs;
  /// @brief Tensor to store the bilinear face integrals where both basis
  /// functions belong to this cell
  Eigen::Tensor<double, 3> m_face_integrals;
  /// @brief Matrix to store the linear face right-hand side contributions
  Eigen::MatrixXd m_face_rhs;
  /// @brief Tensor to store the bilinear face integrals where one basis
  /// function belongs to the neighboring cell
  Eigen::Tensor<double, 4> m_face_integrals_neigh;
  /// @brief Tensor to store the linear face rhs contributions where the test
  /// function belongs to the neighboring cell; shape (nrows, s_n_face_expr,
  /// n_max_neigh) -- dim1 uses s_n_face_expr (total) so getIntegral's
  /// slice_neigh_size = nrows * 1 * s_n_face_expr matches the tensor stride
  Eigen::Tensor<double, 3> m_face_rhs_neigh;

  /// @brief The FEValues object to cache ids, normals and the evaluation of
  /// shape functions and their derivatives
  fe::FeValues<dim> m_fe_values;

  /// @brief Flags indicating whether neighboring cell information is needed
  bool m_need_neigh_cell = -1;
  /// @brief Flags indicating whether neighboring cell values are needed, a
  /// subset of the above, so if this is true the above is true too
  bool m_need_neigh_values = -1;

  using CellNeighInfo = CellManager<MeshType, FeType>::NeighInfo;
  /// @brief Current cell id being integrated, in mesh MPI local enumeration
  index_t m_cell_id = -1;
  /// @brief Current face id being integrated, local to the cell
  index_t m_face_id = -1;
  /// @brief Information about the neighboring cell across the current face
  /// it might be empty if the neighbor is not needed or does not exist
  CellNeighInfo m_cell_neigh_info;
  /// @brief Pointer to the mapping of the current cell being integrated
  const MappingType* m_mapping = nullptr;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_BASE_HPP_
