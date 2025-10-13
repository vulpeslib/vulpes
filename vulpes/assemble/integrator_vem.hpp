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

#ifndef VULPES_ASSEMBLE_INTEGRATOR_VEM_HPP_
#define VULPES_ASSEMBLE_INTEGRATOR_VEM_HPP_

#include <iostream>
#include <memory>
#include <tuple>

#include "vulpes/assemble/integrator_qfree.hpp"
#include "vulpes/assemble/integrator_simplexify.hpp"

namespace vulpes {
namespace assemble {

namespace internal {
// Primary template
template <typename T, typename U>
struct concat_tuples;

// Specialization for when both T and U are tuples
template <typename... Ts, typename... Us>
struct concat_tuples<std::tuple<Ts...>, std::tuple<Us...>> {
  using type = std::tuple<Ts..., Us...>;
};

// Convenience alias
template <typename T, typename U>
using concat_tuples_t = typename concat_tuples<T, U>::type;
}  // namespace internal

/**
 * @brief Class to perform numerical integration of weak form integrals for VEM
 * problems.
 *
 * @warning This class is just a sketch of how VEM integrators should work.
 * In particular, the main ideas are:
 * - The actual integration is done by another integrator (QFree, Simplexify,
 * Gauss, ...)
 * - The weak forms to integrate are the one passed by the user, plus the one
 * requested by the VEM Finite Element space (e.g. the integrals of each pair of
 * scaled monomials).
 * - The VEM finite element space is in charge of computing the "extraMatrices"
 * by using the requested extra integrals. For instance, the matrix "D" is
 * computed by the VEM space using the mass matrix
 */
template <
    typename MeshType,
    typename FeExpressionTuple,
    typename FeExpressionFaceTuple = std::tuple<>>
class WeakFormIntegratorVem {
 public:
  // WARNING: assuming all fe spaces are the same
  using FeType = std::remove_pointer_t<
      std::tuple_element_t<0, FeExpressionTuple>>::FeSpaceType;
  // injecting in the FeExpressionTuple the expression needed to compute
  // local matrices that do not depend only on monomials (e.g. B, D for
  // the laplacian)
  using ExtraExpressionTupleType = FeType::ExtraExpressionTuple;
  using FeExpressionTupleExtended =
      internal::concat_tuples_t<FeExpressionTuple, ExtraExpressionTupleType>;

  using WeakFormMonomialIntegrator = WeakFormIntegratorBase<
      MeshType,
      FeExpressionTupleExtended,
      FeExpressionFaceTuple>;

  static inline constexpr std::size_t dim = MeshType::self_dim;

  enum Backend { IntegratorSimplexifyBackend, IntegratorQFreeBackend };

  WeakFormIntegratorVem(
      const MeshType& mesh,
      CellManager<MeshType, FeType>& cell_manager,
      const FeExpressionTuple& fe_expression,
      const FeExpressionFaceTuple& fe_expression_face = FeExpressionFaceTuple{},
      Backend backend = IntegratorSimplexifyBackend)
      : m_cell_manager(cell_manager),
        m_fe_expression(fe_expression),
        m_fe_expression_face(fe_expression_face) {
    const auto& fe_space = std::get<0>(fe_expression)->feSpace();
    const auto extra_expr = fe_space.getExtraExpression();
    // TODO: lift this variable to be choosen by user
    if (backend == IntegratorSimplexifyBackend) {
      using WeakFormMonomialIntegratorConcrete = WeakFormIntegratorSimplexify<
          MeshType, FeExpressionTupleExtended, FeExpressionFaceTuple>;
      m_moment_integrator =
          std::make_unique<WeakFormMonomialIntegratorConcrete>(
              mesh, cell_manager, std::tuple_cat(fe_expression, extra_expr),
              fe_expression_face);
    } else if (backend == IntegratorQFreeBackend) {
      using WeakFormMonomialIntegratorConcrete = WeakFormIntegratorQFree<
          MeshType, FeExpressionTupleExtended, FeExpressionFaceTuple>;
      m_moment_integrator =
          std::make_unique<WeakFormMonomialIntegratorConcrete>(
              mesh, cell_manager, std::tuple_cat(fe_expression, extra_expr),
              fe_expression_face);
    } else {
      assert(false && "NotImplemented");
      std::cout << "NotImplemented" << std::endl;
    }
  }

  void integrate(MeshType::index_t cell_id) {
    m_moment_integrator->integrate(cell_id);
    // compute the local matrices that are of the FeSpace (e.g. B, D for lapl)
    const auto& fe_space = std::get<0>(m_fe_expression)->feSpace();
    const auto& integrals = m_moment_integrator->getIntegrals();
    const auto dim0 = integrals.dimension(0);
    const auto dim1 = integrals.dimension(1);
    constexpr auto dim2 = std::tuple_size<ExtraExpressionTupleType>{};
    constexpr auto offset = std::tuple_size<FeExpressionTuple>{};
    const Eigen::TensorMap<const Eigen::Tensor<double, 3>> extra_integrals(
        &integrals(0, 0, offset), dim0, dim1, dim2);
    m_extra_matrices =
        fe_space.template computeExtraMatrices<typename MeshType::index_t>(
            m_cell_manager.getCell(cell_id), extra_integrals);
  }

  const auto& getExtraMatrices() const { return m_extra_matrices; }
  const auto& getIntegrals() const {
    return m_moment_integrator->getIntegrals();
  }

 protected:
  CellManager<MeshType, FeType>& m_cell_manager;
  std::unique_ptr<WeakFormMonomialIntegrator> m_moment_integrator = nullptr;

  FeExpressionTuple m_fe_expression;
  FeExpressionFaceTuple m_fe_expression_face;

  std::array<Eigen::MatrixXd, 3> m_extra_matrices;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_VEM_HPP_
