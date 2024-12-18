// ----------------------------------------------------------------------
//
// Copyright (C) 2024 - 2024 by the Vulpes authors.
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

#include "vulpes/assemble/integrator_base.hpp"
#include "vulpes/fe/fe_space.hpp"
#include "vulpes/geometry/simplexify.hpp"
#include "vulpes/quadrature/qlibrary.hpp"

namespace vulpes {
namespace assemble {

template <typename MeshType, typename FeExpression>
class WeakFormIntegratorSimplexify
    : public WeakFormIntegratorBase<
          MeshType, FeExpression,
          WeakFormIntegratorSimplexify<MeshType, FeExpression>> {
 public:
  static inline constexpr std::size_t dim = MeshType::self_dim;

  WeakFormIntegratorSimplexify(
      const MeshType &mesh, const dofs::DofHandler<MeshType> &dof_handler,
      const fe::FeExpressionBase<dim, FeExpression> &fe_expression)
      : WeakFormIntegratorBase<
            MeshType, FeExpression,
            WeakFormIntegratorSimplexify<MeshType, FeExpression>>(
            mesh, dof_handler, fe_expression) {
    const std::size_t order = fe_expression.computeOrder() + 1;
    m_qrule_d_ref = qrule::QuadratureLibrary<dim, double>::getRule(
        qrule::QuadratureElemType::Simplex, order);
    m_qrule_d = *m_qrule_d_ref;
    //
    m_qrule_bndry_d_ref = qrule::QuadratureLibrary<dim - 1, double>::getRule(
        qrule::QuadratureElemType::Simplex, order);
    m_qrule_bndry_d.nodes.resize(m_qrule_bndry_d_ref->nodes.size());
  }

  void integrate(MeshType::index_t cell_id) {
    std::cout << std::setprecision(17) << std::scientific;

    this->m_integrals.setZero();
    const std::size_t n_q_nodes_simplex = m_qrule_d.nodes.size();
    const auto n_dof_loc = this->m_fe_expression.feSpace().getBasis().size();

    // TODO: cache cell
    auto cell = geometry::Cell2D<double>{this->m_mesh, cell_id, true};
    const geometry::CartesianMapping<double, dim> mapping(cell);

    // map cell to [-1, 1]^n
    for (int64_t i = 0; i < cell.vtxs().cols(); ++i) {
      mapping.transformInv_({&cell.vtxs()(0, i), dim});
    }
    geometry::Simplexify<dim> simplexification(cell);
    const auto &simplex = simplexification.getSimplexesList();
    const auto &vertexes = simplexification.getPointList();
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
      const auto &fe_space = this->m_fe_expression.feSpace();
      // update evaluations and mappings
      m_fe_values.evalOnReferenceFrame(fe_space.getBasisFast(), m_qrule_d);
      m_fe_values.evalAndApplyMapping(mapping,
                                      fe::UpdateGradients | fe::UpdateWeights);
      // apply quadrature rule for each pair basis function (i, j)
      for (std::size_t q = 0; q < n_q_nodes_simplex; ++q) {
        for (std::size_t i = 0; i < n_dof_loc; ++i) {
          for (std::size_t j = 0; j < n_dof_loc; ++j) {
            this->m_integrals(i, j) +=
                this->m_fe_expression.evaluate(m_fe_values, i, j, q) *
                m_fe_values.weights()[q];
          }
        }
      }
    }

    // loop on faces
    this->m_face_integrals.setZero();
    const std::size_t n_q_nodes_subsimplex = m_qrule_bndry_d.nodes.size();
    const auto subsimplexes = simplexification.getSubsimplexesFacets();
    const auto nsubsimplexes = subsimplexes.cols();
    for (int64_t k = 0; k < nsubsimplexes; ++k) {
      // build the transformation from the reference simplex
      const Eigen::Vector<int32_t, dim> simplex = subsimplexes.col(k);
      const Eigen::Vector<double, dim> traslation = cell.vtxs().col(simplex[0]);
      const Eigen::Vector<double, dim> traslation_physical =
          mapping.transform(traslation);
      Eigen::Matrix<double, dim, dim - 1> jacobian;
      Eigen::Matrix<double, dim, dim - 1> jacobian_physical;
      for (std::size_t d = 0; d < dim - 1; ++d) {
        jacobian.col(d) = cell.vtxs().col(simplex[d + 1]) - traslation;
        jacobian_physical.col(d) =
            mapping.transform(cell.vtxs().col(simplex[d + 1])) -
            traslation_physical;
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

      const auto &fe_space = this->m_fe_expression.feSpace();
      // update evaluations and mappings
      m_fe_values.evalOnReferenceFrame(fe_space.getBasisFast(),
                                       m_qrule_bndry_d);
      m_fe_values.setFaceNormal(vmath::normal(jacobian_physical).normalized());
      auto bnd_mapping = mapping;
      const auto bnd_det = jacobian_physical.norm();
      bnd_mapping.setJacobianDet(bnd_det);
      m_fe_values.evalAndApplyMapping(bnd_mapping, fe::UpdateGradients |
                                                       fe::UpdateValues |
                                                       fe::UpdateWeights);
      // std::cout << "norm" << bnd_det << std::endl;
      // std::cout << "p"
      //           << mapping.transform(cell.vtxs().col(simplex[0]).transpose())
      //           << std::endl;
      // std::cout << "p"
      //           << mapping.transform(cell.vtxs().col(simplex[1]).transpose())
      //           << std::endl;
      // std::cout << "n" << m_fe_values.getFaceNormal().transpose() <<
      // std::endl; std::cout << "phi" << std::endl; std::cout <<
      // m_fe_values.getShapeEval() << std::endl; std::cout << "grad x" <<
      // std::endl; const auto &grads = m_fe_values.getGradEval(); for (int i =
      // 0; i < grads.rows(); ++i) {
      //   for (int j = 0; j < grads.cols(); ++j) {
      //     std::cout << grads(i, j)[0] << " ";
      //   }
      //   std::cout << std::endl;
      // }
      // std::cout << "grad y" << std::endl;
      // for (int i = 0; i < grads.rows(); ++i) {
      //   for (int j = 0; j < grads.cols(); ++j) {
      //     std::cout << grads(i, j)[1] << " ";
      //   }
      //   std::cout << std::endl;
      // }

      // apply quadrature rule for each pair basis function (i, j)
      for (std::size_t q = 0; q < n_q_nodes_subsimplex; ++q) {
        for (std::size_t i = 0; i < n_dof_loc; ++i) {
          for (std::size_t j = 0; j < n_dof_loc; ++j) {
            this->m_face_integrals(i, j) +=
                this->m_fe_expression.evaluate(m_fe_values, i, j, q) *
                m_fe_values.weights()[q];
          }
        }
      }
      // std::cout << "w" << std::endl;
      // std::cout << m_fe_values.weights().transpose() << std::endl;
      // std::cout << "tmp" << std::endl;
      // std::cout << tmp << std::endl;
      // std::cout << "==================" << std::endl;
    }
  }

 protected:
  fe::FeValues<dim> m_fe_values;
  std::shared_ptr<qrule::QuadratureRule<double, dim>> m_qrule_d_ref;
  qrule::QuadratureRule<double, dim> m_qrule_d;
  std::shared_ptr<qrule::QuadratureRule<double, dim - 1>> m_qrule_bndry_d_ref;
  qrule::QuadratureRule<double, dim> m_qrule_bndry_d;
};

}  // namespace assemble
}  // namespace vulpes

#endif  // VULPES_ASSEMBLE_INTEGRATOR_SIMPLEXIFY_HPP_
